import pandas as pd
import numpy as np
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import AutoProcessor, AutoModel, AutoTokenizer
from PIL import Image, ImageEnhance, ImageFilter
import torch.cuda.amp as amp
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score, 
                             confusion_matrix, roc_auc_score, classification_report)
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

class Config:
    siglip_model_name = "google/siglip-base-patch16-224"
    
    hidden_size = 512
    dropout_rate = 0.4
    
    batch_size = 24
    learning_rate = 1e-4
    num_epochs_base = 20
    num_epochs_stacked = 25
    gradient_accumulation_steps = 2
    
    use_amp = True
    num_workers = 4
    
    use_probabilities = True
    use_features = False
    
    use_class_balancing = True
    use_focal_loss = True
    focal_loss_gamma = 2.5
    focal_loss_alpha = 0.75
    
    use_augmentation = True
    augmentation_prob = 0.4
    
    early_stopping_patience = 7
    
    text_model_path = 'siglip_text_only_model.pth'
    image_model_path = 'siglip_image_only_model.pth'
    stacked_model_path = 'siglip_stacked_ensemble.pth'
    results_path = 'siglip_all_models_comparison.csv'

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.5, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        BCE_loss = nn.BCEWithLogitsLoss(reduction='none')(inputs, targets)
        pt = torch.exp(-BCE_loss)
        
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        F_loss = alpha_t * (1 - pt) ** self.gamma * BCE_loss
        
        if self.reduction == 'mean':
            return torch.mean(F_loss)
        elif self.reduction == 'sum':
            return torch.sum(F_loss)
        return F_loss

class ImageAugmentation:
    def __init__(self, prob=0.5):
        self.prob = prob
        
    def __call__(self, image):
        if torch.rand(1).item() < self.prob:
            enhancer = ImageEnhance.Brightness(image)
            image = enhancer.enhance(0.7 + 0.6 * torch.rand(1).item())
            
        if torch.rand(1).item() < self.prob:
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(0.7 + 0.6 * torch.rand(1).item())
            
        if torch.rand(1).item() < self.prob:
            enhancer = ImageEnhance.Color(image)
            image = enhancer.enhance(0.8 + 0.4 * torch.rand(1).item())
            
        if torch.rand(1).item() < self.prob / 2:
            image = image.filter(ImageFilter.GaussianBlur(radius=1))
            
        return image

class TextOnlyDataset(Dataset):
    def __init__(self, dataframe, tokenizer, config=None, is_train=False):
        self.dataframe = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.texts = dataframe['ad_text'].tolist()
        self.labels = dataframe['text_label'].values
        
    def __len__(self):
        return len(self.dataframe)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        text_inputs = self.tokenizer(
            text, 
            return_tensors="pt", 
            padding='max_length', 
            truncation=True, 
            max_length=64
        )
        text_inputs = {k: v.squeeze(0) for k, v in text_inputs.items()}
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        
        return text_inputs, label


class ImageOnlyDataset(Dataset):
    def __init__(self, dataframe, processor, base_dir, config=None, is_train=False):
        self.dataframe = dataframe.reset_index(drop=True)
        self.processor = processor
        self.base_dir = base_dir
        self.config = config
        self.is_train = is_train
        self.augmentor = ImageAugmentation(prob=config.augmentation_prob) if \
                        is_train and config.use_augmentation else None
        
        self.image_paths = [os.path.join(base_dir, path) 
                           for path in dataframe['image_path'].tolist()]
        self.labels = dataframe['image_label'].values
        self.blank_image = Image.new('RGB', (224, 224), color='black')
        
    def __len__(self):
        return len(self.dataframe)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert('RGB')
            if self.is_train and self.augmentor:
                image = self.augmentor(image)
            if image.size != (224, 224):
                image = image.resize((224, 224))
        except (IOError, OSError):
            image = self.blank_image
        
        image_inputs = self.processor(images=image, return_tensors="pt")
        image_inputs = {k: v.squeeze(0) for k, v in image_inputs.items()}
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        
        return image_inputs, label


class StackedDataset(Dataset):
    def __init__(self, dataframe, tokenizer, processor, base_dir, 
                 config=None, is_train=False):
        self.dataframe = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.processor = processor
        self.base_dir = base_dir
        self.config = config
        self.is_train = is_train
        self.augmentor = ImageAugmentation(prob=config.augmentation_prob) if \
                        is_train and config.use_augmentation else None
        
        self.texts = dataframe['ad_text'].tolist()
        self.image_paths = [os.path.join(base_dir, path) 
                           for path in dataframe['image_path'].tolist()]
        self.labels = dataframe['final_label'].values
        
        self.blank_image = Image.new('RGB', (224, 224), color='black')
        
    def __len__(self):
        return len(self.dataframe)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        text_inputs = self.tokenizer(
            text, 
            return_tensors="pt", 
            padding='max_length', 
            truncation=True, 
            max_length=64
        )
        text_inputs = {k: v.squeeze(0) for k, v in text_inputs.items()}
        
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert('RGB')
            if self.is_train and self.augmentor:
                image = self.augmentor(image)
            if image.size != (224, 224):
                image = image.resize((224, 224))
        except (IOError, OSError):
            image = self.blank_image
        
        image_inputs = self.processor(images=image, return_tensors="pt")
        image_inputs = {k: v.squeeze(0) for k, v in image_inputs.items()}
        
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        
        return text_inputs, image_inputs, label

class TextOnlyModel(nn.Module):
    def __init__(self, config):
        super(TextOnlyModel, self).__init__()
        self.siglip_model = AutoModel.from_pretrained(config.siglip_model_name)
        
        for param in self.siglip_model.parameters():
            param.requires_grad = False
        
        embedding_dim = self.siglip_model.config.text_config.hidden_size
        
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, config.hidden_size),
            nn.LayerNorm(config.hidden_size),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate / 2),
            nn.Linear(config.hidden_size // 2, 1)
        )
        
    def forward(self, text_inputs):
        text_features = self.siglip_model.get_text_features(**text_inputs)
        logits = self.classifier(text_features)
        return logits.squeeze(-1)
    
    def get_features(self, text_inputs):
        return self.siglip_model.get_text_features(**text_inputs)


class ImageOnlyModel(nn.Module):
    def __init__(self, config):
        super(ImageOnlyModel, self).__init__()
        self.siglip_model = AutoModel.from_pretrained(config.siglip_model_name)
        
        for param in self.siglip_model.parameters():
            param.requires_grad = False
        
        embedding_dim = self.siglip_model.config.vision_config.hidden_size
        
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, config.hidden_size),
            nn.LayerNorm(config.hidden_size),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate / 2),
            nn.Linear(config.hidden_size // 2, 1)
        )
        
    def forward(self, image_inputs):
        image_features = self.siglip_model.get_image_features(**image_inputs)
        logits = self.classifier(image_features)
        return logits.squeeze(-1)
    
    def get_features(self, image_inputs):
        return self.siglip_model.get_image_features(**image_inputs)


class StackedEnsembleModel(nn.Module):
    def __init__(self, config, text_model, image_model):
        super(StackedEnsembleModel, self).__init__()
        self.text_model = text_model
        self.image_model = image_model
        self.config = config
        
        for param in self.text_model.parameters():
            param.requires_grad = False
        for param in self.image_model.parameters():
            param.requires_grad = False
        
        self.text_model.eval()
        self.image_model.eval()
        
        if config.use_features:
            embedding_dim = 768
            input_size = embedding_dim * 2
            
            self.meta_classifier = nn.Sequential(
                nn.Linear(input_size, 256),
                nn.LayerNorm(256),
                nn.ReLU(),
                nn.Dropout(config.dropout_rate),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(config.dropout_rate / 2),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(config.dropout_rate / 2),
                nn.Linear(64, 1)
            )
        else:
            input_size = 2
            
            self.meta_classifier = nn.Sequential(
                nn.Linear(input_size, 32),
                nn.ReLU(),
                nn.Dropout(config.dropout_rate),
                nn.Linear(32, 16),
                nn.ReLU(),
                nn.Dropout(config.dropout_rate / 2),
                nn.Linear(16, 1)
            )
    
    def forward(self, text_inputs, image_inputs):
        with torch.no_grad():
            if self.config.use_features:
                text_features = self.text_model.get_features(text_inputs)
                image_features = self.image_model.get_features(image_inputs)
                stacked_input = torch.cat([text_features, image_features], dim=1)
            else:
                text_logits = self.text_model(text_inputs)
                image_logits = self.image_model(image_inputs)
                
                text_prob = torch.sigmoid(text_logits)
                image_prob = torch.sigmoid(image_logits)
                
                if text_prob.dim() == 0:
                    text_prob = text_prob.unsqueeze(0)
                if image_prob.dim() == 0:
                    image_prob = image_prob.unsqueeze(0)
                    
                if text_prob.dim() == 1:
                    text_prob = text_prob.unsqueeze(1)
                if image_prob.dim() == 1:
                    image_prob = image_prob.unsqueeze(1)
                
                stacked_input = torch.cat([text_prob, image_prob], dim=1)
        
        meta_logits = self.meta_classifier(stacked_input)
        return meta_logits.squeeze(-1)

def create_weighted_sampler(labels):
    class_counts = Counter(labels.numpy())
    total_count = len(labels)
    
    class_weights = {
        cls: total_count / (len(class_counts) * count) 
        for cls, count in class_counts.items()
    }
    
    sample_weights = [class_weights[cls] for cls in labels.numpy()]
    sampler = WeightedRandomSampler(
        sample_weights, 
        len(sample_weights),
        replacement=True
    )
    return sampler

def evaluate_base_model(model, data_loader, model_type='text'):
    model.eval()
    preds, probs_list, labels_list = [], [], []
    
    with torch.no_grad():
        for batch in data_loader:
            inputs, labels = batch
            inputs = {k: v.to(device) for k, v in inputs.items()}
            logits = model(inputs)
            
            probs = torch.sigmoid(logits)
            
            if probs.dim() == 0:
                probs_list.append(probs.item())
                preds.append(int((probs > 0.5).item()))
            else:
                probs_list.extend(probs.cpu().numpy().tolist())
                preds.extend((probs > 0.5).cpu().numpy().astype(int).tolist())
            
            labels_list.extend(labels.numpy().tolist())
    
    probs_array = np.array(probs_list)
    labels_array = np.array(labels_list)
    preds_array = np.array(preds)
    
    acc = accuracy_score(labels_array, preds_array)
    f1_macro = f1_score(labels_array, preds_array, average='macro', zero_division=0)
    
    if len(np.unique(labels_array)) > 1:
        auc = roc_auc_score(labels_array, probs_array)
    else:
        auc = 0.5
    
    return acc, f1_macro, auc


def evaluate_stacked_model(model, data_loader):
    model.eval()
    preds, probs_list, labels_list = [], [], []
    
    with torch.no_grad():
        for batch in data_loader:
            text_inputs, image_inputs, labels = batch
            
            text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
            image_inputs = {k: v.to(device) for k, v in image_inputs.items()}
            
            logits = model(text_inputs, image_inputs)
            probs = torch.sigmoid(logits)
            
            if probs.dim() == 0:
                probs_list.append(probs.item())
                preds.append(int((probs > 0.5).item()))
            else:
                probs_list.extend(probs.cpu().numpy().tolist())
                preds.extend((probs > 0.5).cpu().numpy().astype(int).tolist())
            
            labels_list.extend(labels.numpy().tolist())
    
    probs_array = np.array(probs_list)
    labels_array = np.array(labels_list)
    preds_array = np.array(preds)
    
    acc = accuracy_score(labels_array, preds_array)
    f1_binary = f1_score(labels_array, preds_array, zero_division=0)
    f1_macro = f1_score(labels_array, preds_array, average='macro', zero_division=0)
    precision = precision_score(labels_array, preds_array, zero_division=0)
    recall = recall_score(labels_array, preds_array, zero_division=0)
    
    if len(np.unique(labels_array)) > 1:
        auc = roc_auc_score(labels_array, probs_array)
    else:
        auc = 0.5
    
    return acc, f1_binary, f1_macro, precision, recall, auc

def train_base_model(model, train_loader, val_loader, config, model_type='text'):
    model.to(device)
    
    if config.use_focal_loss:
        criterion = FocalLoss(alpha=config.focal_loss_alpha, gamma=config.focal_loss_gamma)
    else:
        criterion = nn.BCEWithLogitsLoss()
    
    optimizer = optim.AdamW(model.classifier.parameters(), lr=config.learning_rate, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)
    scaler = amp.GradScaler(enabled=config.use_amp)
    
    print(f"TRAINING {model_type.upper()}-ONLY MODEL (SigLIP)")
    
    best_val_f1 = 0
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(config.num_epochs_base):
        model.train()
        train_loss = 0
        train_preds, train_labels = [], []
        optimizer.zero_grad()
        
        for i, batch in enumerate(train_loader):
            inputs, labels = batch
            inputs = {k: v.to(device) for k, v in inputs.items()}
            labels = labels.to(device)
            
            with amp.autocast(enabled=config.use_amp):
                logits = model(inputs)
                loss = criterion(logits, labels) / config.gradient_accumulation_steps
            
            scaler.scale(loss).backward()
            
            if (i + 1) % config.gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.classifier.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            
            train_loss += loss.item() * config.gradient_accumulation_steps
            
            with torch.no_grad():
                probs = torch.sigmoid(logits)
                if probs.dim() == 0:
                    train_preds.append(int((probs > 0.5).item()))
                else:
                    train_preds.extend((probs > 0.5).cpu().numpy().astype(int).tolist())
                train_labels.extend(labels.cpu().numpy().tolist())
        
        train_loss /= len(train_loader)
        train_acc = accuracy_score(train_labels, train_preds)
        train_f1 = f1_score(train_labels, train_preds, average='macro', zero_division=0)
        
        val_acc, val_f1, val_auc = evaluate_base_model(model, val_loader, model_type)
        scheduler.step(val_f1)
        
        print(f"Epoch {epoch+1}/{config.num_epochs_base}:")
        print(f"  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, F1: {train_f1:.4f}")
        print(f"  Val   - Acc: {val_acc:.4f}, F1: {val_f1:.4f}, AUC: {val_auc:.4f}")
        
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0
            best_model_state = model.state_dict().copy()
            print(f"  ✓ New best F1: {best_val_f1:.4f}")
        else:
            patience_counter += 1
            print(f"  Patience: {patience_counter}/{config.early_stopping_patience}")
            
            if patience_counter >= config.early_stopping_patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break
    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"\n✓ Loaded best model with F1: {best_val_f1:.4f}")
    
    return model


def train_stacked_model(model, train_loader, val_loader, config):
    model.to(device)
    
    if config.use_focal_loss:
        criterion = FocalLoss(alpha=config.focal_loss_alpha, gamma=config.focal_loss_gamma)
    else:
        criterion = nn.BCEWithLogitsLoss()
    
    optimizer = optim.AdamW(model.meta_classifier.parameters(), lr=config.learning_rate, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)
    scaler = amp.GradScaler(enabled=config.use_amp)
    
    print(f"Mode: {'Feature-based' if config.use_features else 'Probability-based'}")
    
    best_val_f1 = 0
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(config.num_epochs_stacked):
        model.train()
        train_loss = 0
        train_preds, train_labels = [], []
        optimizer.zero_grad()
        
        for i, batch in enumerate(train_loader):
            text_inputs, image_inputs, labels = batch
            
            text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
            image_inputs = {k: v.to(device) for k, v in image_inputs.items()}
            labels = labels.to(device)
            
            with amp.autocast(enabled=config.use_amp):
                logits = model(text_inputs, image_inputs)
                loss = criterion(logits, labels) / config.gradient_accumulation_steps
            
            scaler.scale(loss).backward()
            
            if (i + 1) % config.gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.meta_classifier.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            
            train_loss += loss.item() * config.gradient_accumulation_steps
            
            with torch.no_grad():
                probs = torch.sigmoid(logits)
                if probs.dim() == 0:
                    train_preds.append(int((probs > 0.5).item()))
                else:
                    train_preds.extend((probs > 0.5).cpu().numpy().astype(int).tolist())
                train_labels.extend(labels.cpu().numpy().tolist())
        
        train_loss /= len(train_loader)
        train_acc = accuracy_score(train_labels, train_preds)
        train_f1 = f1_score(train_labels, train_preds, average='macro', zero_division=0)
        
        val_acc, val_f1_bin, val_f1_macro, val_prec, val_rec, val_auc = \
            evaluate_stacked_model(model, val_loader)
        
        scheduler.step(val_f1_macro)
        
        print(f"Epoch {epoch+1}/{config.num_epochs_stacked}:")
        print(f"  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, F1: {train_f1:.4f}")
        print(f"  Val   - Acc: {val_acc:.4f}, F1-Macro: {val_f1_macro:.4f}, AUC: {val_auc:.4f}")
        
        if val_f1_macro > best_val_f1:
            best_val_f1 = val_f1_macro
            patience_counter = 0
            best_model_state = model.state_dict().copy()
            print(f"   New best F1-Macro: {best_val_f1:.4f}")
        else:
            patience_counter += 1
            print(f"  Patience: {patience_counter}/{config.early_stopping_patience}")
            
            if patience_counter >= config.early_stopping_patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break
    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"\n Loaded best model with F1-Macro: {best_val_f1:.4f}")
    
    return model

def test_model_comprehensive(model, test_loader, model_name='Model', is_stacked=False):
    """Comprehensive test with detailed metrics"""
    model.eval()
    preds, probs_list, true_labels = [], [], []
    
    with torch.no_grad():
        for batch in test_loader:
            if is_stacked:
                text_inputs, image_inputs, labels = batch
                text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
                image_inputs = {k: v.to(device) for k, v in image_inputs.items()}
                logits = model(text_inputs, image_inputs)
            else:
                inputs, labels = batch
                inputs = {k: v.to(device) for k, v in inputs.items()}
                logits = model(inputs)
            
            probs = torch.sigmoid(logits)
            
            if probs.dim() == 0:
                probs_list.append(probs.item())
                preds.append(int((probs > 0.5).item()))
            else:
                probs_list.extend(probs.cpu().numpy().tolist())
                preds.extend((probs > 0.5).cpu().numpy().astype(int).tolist())
            
            true_labels.extend(labels.numpy().tolist())
    
    probs_array = np.array(probs_list)
    true_labels_array = np.array(true_labels)
    preds_array = np.array(preds)
    
    accuracy = accuracy_score(true_labels_array, preds_array)
    precision = precision_score(true_labels_array, preds_array, zero_division=0)
    recall = recall_score(true_labels_array, preds_array, zero_division=0)
    f1_binary = f1_score(true_labels_array, preds_array, zero_division=0)
    f1_macro = f1_score(true_labels_array, preds_array, average='macro', zero_division=0)
    f1_weighted = f1_score(true_labels_array, preds_array, average='weighted', zero_division=0)
    
    if len(np.unique(true_labels_array)) > 1:
        auc = roc_auc_score(true_labels_array, probs_array)
    else:
        auc = 0.5
    
    print(f"\n{'='*80}")
    print(f"{model_name.upper()} - TEST RESULTS")
    print(f"{'='*80}")
    
    print(f"  Accuracy:         {accuracy:.4f}")
    print(f"  Precision:        {precision:.4f}")
    print(f"  Recall:           {recall:.4f}")
    print(f"  F1 Binary:        {f1_binary:.4f}")
    print(f"  F1 Macro:         {f1_macro:.4f}")
    print(f"  F1 Weighted:      {f1_weighted:.4f}")
    print(f"  AUC-ROC:          {auc:.4f}")
    
    cm = confusion_matrix(true_labels_array, preds_array)
    print(f"                 Predicted")
    print(f"                 NOT-CB  CLICKBAIT")
    print(f"  Actual NOT-CB    {cm[0,0]:<6}  {cm[0,1]:<6}")
    print(f"  Actual CB        {cm[1,0]:<6}  {cm[1,1]:<6}")
    
    print(f"\n📋 CLASSIFICATION REPORT:")
    print(classification_report(true_labels_array, preds_array, 
                               target_names=['NOT-CLICKBAIT', 'CLICKBAIT']))
    
    return accuracy, precision, recall, f1_binary, f1_macro, f1_weighted, auc

if __name__ == "__main__":
    
    # Load data
    print("\n Loading datasets...")
    train_df = pd.read_csv('dataset_splits/train_data.csv')
    val_df = pd.read_csv('dataset_splits/val_data.csv')
    test_df = pd.read_csv('dataset_splits/test_data.csv')
    
    print(f"  Train size: {len(train_df)}")
    print(f"  Val size:   {len(val_df)}")
    print(f"  Test size:  {len(test_df)}")
    
    print(f"  Text labels  - Train: {train_df['text_label'].value_counts().to_dict()}")
    print(f"  Image labels - Train: {train_df['image_label'].value_counts().to_dict()}")
    print(f"  Final labels - Train: {train_df['final_label'].value_counts().to_dict()}")
    
    base_dir = os.getcwd()
    config = Config()
    
    tokenizer = AutoTokenizer.from_pretrained(config.siglip_model_name)
    processor = AutoProcessor.from_pretrained(config.siglip_model_name)
    
    all_models_exist = (
        os.path.exists(config.text_model_path) and
        os.path.exists(config.image_model_path) and
        os.path.exists(config.stacked_model_path)
    )
    
    if all_models_exist:
        print(f"  1. {config.text_model_path}")
        print(f"  2. {config.image_model_path}")
        print(f"  3. {config.stacked_model_path}")
        print("\nLoading models for inference...")
        
        # Create test datasets
        text_test_dataset = TextOnlyDataset(test_df, tokenizer, config=config)
        image_test_dataset = ImageOnlyDataset(test_df, processor, base_dir, config=config)
        stacked_test_dataset = StackedDataset(test_df, tokenizer, processor, base_dir, config=config)
        
        text_test_loader = DataLoader(
            text_test_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=True
        )
        
        image_test_loader = DataLoader(
            image_test_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=True
        )
        
        stacked_test_loader = DataLoader(
            stacked_test_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=True
        )
        
        text_model = TextOnlyModel(config)
        text_model.load_state_dict(torch.load(config.text_model_path, map_location=device))
        text_model.to(device)
        print(" Text model loaded successfully")
        
        print("\n Testing text model...")
        text_acc, text_prec, text_rec, text_f1_bin, text_f1_macro, text_f1_weighted, text_auc = \
            test_model_comprehensive(text_model, text_test_loader, 
                                    model_name='Text-Only Model (SigLIP)', is_stacked=False)
        
        # Load and test image model
        print("LOADING IMAGE-ONLY MODEL")
        image_model = ImageOnlyModel(config)
        image_model.load_state_dict(torch.load(config.image_model_path, map_location=device))
        image_model.to(device)
        print(" Image model loaded successfully")
        
        print("\n Testing image model...")
        image_acc, image_prec, image_rec, image_f1_bin, image_f1_macro, image_f1_weighted, image_auc = \
            test_model_comprehensive(image_model, image_test_loader, 
                                    model_name='Image-Only Model (SigLIP)', is_stacked=False)
        
        print("LOADING STACKED ENSEMBLE MODEL")
        stacked_model = StackedEnsembleModel(config, text_model, image_model)
        stacked_model.load_state_dict(torch.load(config.stacked_model_path, map_location=device))
        stacked_model.to(device)
        print(" Stacked model loaded successfully")
        
        stacked_acc, stacked_prec, stacked_rec, stacked_f1_bin, stacked_f1_macro, \
            stacked_f1_weighted, stacked_auc = \
            test_model_comprehensive(stacked_model, stacked_test_loader, 
                                    model_name='Stacked Ensemble Model (SigLIP)', is_stacked=True)
        
        print("FINAL COMPARISON - ALL MODELS")
        
        comparison_df = pd.DataFrame({
            'Model': ['Text-Only (SigLIP)', 'Image-Only (SigLIP)', 'Stacked Ensemble (SigLIP)'],
            'Ground_Truth': ['text_label', 'image_label', 'final_label'],
            'Accuracy': [text_acc, image_acc, stacked_acc],
            'Precision': [text_prec, image_prec, stacked_prec],
            'Recall': [text_rec, image_rec, stacked_rec],
            'F1_Binary': [text_f1_bin, image_f1_bin, stacked_f1_bin],
            'F1_Macro': [text_f1_macro, image_f1_macro, stacked_f1_macro],
            'F1_Weighted': [text_f1_weighted, image_f1_weighted, stacked_f1_weighted],
            'AUC': [text_auc, image_auc, stacked_auc]
        })
        
        
    else:
        missing_models = []
        if not os.path.exists(config.text_model_path):
            missing_models.append(config.text_model_path)
        if not os.path.exists(config.image_model_path):
            missing_models.append(config.image_model_path)
        if not os.path.exists(config.stacked_model_path):
            missing_models.append(config.stacked_model_path)
        
        print("\nMissing models:")
        for model in missing_models:
            print(f"   {model}")
        
        user_input = input("\nDo you want to train all models? (yes/no): ").strip().lower()
        
        if user_input in ['yes', 'y']:
            
            print("PHASE 1: TEXT-ONLY MODEL")
            print("Input: ad_text → Output: text_label")
            text_train_dataset = TextOnlyDataset(train_df, tokenizer, config=config, is_train=True)
            text_val_dataset = TextOnlyDataset(val_df, tokenizer, config=config)
            text_test_dataset = TextOnlyDataset(test_df, tokenizer, config=config)
            
            text_train_sampler = create_weighted_sampler(
                torch.tensor(train_df['text_label'].values)
            ) if config.use_class_balancing else None
            
            text_train_loader = DataLoader(
                text_train_dataset,
                batch_size=config.batch_size,
                shuffle=(text_train_sampler is None),
                sampler=text_train_sampler,
                num_workers=config.num_workers,
                pin_memory=True,
                drop_last=True
            )
            
            text_val_loader = DataLoader(
                text_val_dataset,
                batch_size=config.batch_size,
                shuffle=False,
                num_workers=config.num_workers,
                pin_memory=True
            )
            
            text_test_loader = DataLoader(
                text_test_dataset,
                batch_size=config.batch_size,
                shuffle=False,
                num_workers=config.num_workers,
                pin_memory=True
            )
            
            print("\n Starting text model training...")
            text_model = TextOnlyModel(config)
            text_model = train_base_model(text_model, text_train_loader, text_val_loader, 
                                          config, model_type='text')
            
            torch.save(text_model.state_dict(), config.text_model_path)
            print(f"\nText model saved: {config.text_model_path}")
            
            text_acc, text_prec, text_rec, text_f1_bin, text_f1_macro, text_f1_weighted, text_auc = \
                test_model_comprehensive(text_model, text_test_loader, 
                                        model_name='Text-Only Model (SigLIP)', is_stacked=False)
            
            print("PHASE 2: IMAGE-ONLY MODEL")
            print("Input: image → Output: image_label")
            
            image_train_dataset = ImageOnlyDataset(train_df, processor, base_dir, 
                                                  config=config, is_train=True)
            image_val_dataset = ImageOnlyDataset(val_df, processor, base_dir, config=config)
            image_test_dataset = ImageOnlyDataset(test_df, processor, base_dir, config=config)
            
            image_train_sampler = create_weighted_sampler(
                torch.tensor(train_df['image_label'].values)
            ) if config.use_class_balancing else None
            
            image_train_loader = DataLoader(
                image_train_dataset,
                batch_size=config.batch_size,
                shuffle=(image_train_sampler is None),
                sampler=image_train_sampler,
                num_workers=config.num_workers,
                pin_memory=True,
                drop_last=True
            )
            
            image_val_loader = DataLoader(
                image_val_dataset,
                batch_size=config.batch_size,
                shuffle=False,
                num_workers=config.num_workers,
                pin_memory=True
            )
            
            image_test_loader = DataLoader(
                image_test_dataset,
                batch_size=config.batch_size,
                shuffle=False,
                num_workers=config.num_workers,
                pin_memory=True
            )
            
            image_model = ImageOnlyModel(config)
            image_model = train_base_model(image_model, image_train_loader, image_val_loader, 
                                           config, model_type='image')
            
            torch.save(image_model.state_dict(), config.image_model_path)
            print(f"\n Image model saved: {config.image_model_path}")
            
            image_acc, image_prec, image_rec, image_f1_bin, image_f1_macro, image_f1_weighted, image_auc = \
                test_model_comprehensive(image_model, image_test_loader, 
                                        model_name='Image-Only Model (SigLIP)', is_stacked=False)
            
            print("PHASE 3: STACKED ENSEMBLE MODEL")
            print("Input: ad_text + image → Output: final_label")
            
            stacked_train_dataset = StackedDataset(train_df, tokenizer, processor, base_dir, 
                                                  config=config, is_train=True)
            stacked_val_dataset = StackedDataset(val_df, tokenizer, processor, base_dir, 
                                                config=config)
            stacked_test_dataset = StackedDataset(test_df, tokenizer, processor, base_dir, 
                                                 config=config)
            
            stacked_train_sampler = create_weighted_sampler(
                torch.tensor(train_df['final_label'].values)
            ) if config.use_class_balancing else None
            
            stacked_train_loader = DataLoader(
                stacked_train_dataset,
                batch_size=config.batch_size,
                shuffle=(stacked_train_sampler is None),
                sampler=stacked_train_sampler,
                num_workers=config.num_workers,
                pin_memory=True,
                drop_last=True
            )
            
            stacked_val_loader = DataLoader(
                stacked_val_dataset,
                batch_size=config.batch_size,
                shuffle=False,
                num_workers=config.num_workers,
                pin_memory=True
            )
            
            stacked_test_loader = DataLoader(
                stacked_test_dataset,
                batch_size=config.batch_size,
                shuffle=False,
                num_workers=config.num_workers,
                pin_memory=True
            )
            
            text_model.load_state_dict(torch.load(config.text_model_path, map_location=device))
            image_model.load_state_dict(torch.load(config.image_model_path, map_location=device))
            print(" Base models loaded successfully")
            
            stacked_model = StackedEnsembleModel(config, text_model, image_model)
            
            stacked_model = train_stacked_model(stacked_model, stacked_train_loader, 
                                               stacked_val_loader, config)
            
            torch.save(stacked_model.state_dict(), config.stacked_model_path)
            print(f"\n Stacked model saved: {config.stacked_model_path}")
            
            print("\n Testing stacked ensemble...")
            stacked_acc, stacked_prec, stacked_rec, stacked_f1_bin, stacked_f1_macro, \
                stacked_f1_weighted, stacked_auc = \
                test_model_comprehensive(stacked_model, stacked_test_loader, 
                                        model_name='Stacked Ensemble Model (SigLIP)', is_stacked=True)
            
            
            comparison_df = pd.DataFrame({
                'Model': ['Text-Only (SigLIP)', 'Image-Only (SigLIP)', 'Stacked Ensemble (SigLIP)'],
                'Ground_Truth': ['text_label', 'image_label', 'final_label'],
                'Accuracy': [text_acc, image_acc, stacked_acc],
                'Precision': [text_prec, image_prec, stacked_prec],
                'Recall': [text_rec, image_rec, stacked_rec],
                'F1_Binary': [text_f1_bin, image_f1_bin, stacked_f1_bin],
                'F1_Macro': [text_f1_macro, image_f1_macro, stacked_f1_macro],
                'F1_Weighted': [text_f1_weighted, image_f1_weighted, stacked_f1_weighted],
                'AUC': [text_auc, image_auc, stacked_auc]
            })
            
            print(f"  1. {config.text_model_path}")
            print(f"  2. {config.image_model_path}")
            print(f"  3. {config.stacked_model_path}")
            print(f"  4. {config.results_path}")
            
        else:
            print("\nTraining cancelled. Exiting...")
    
