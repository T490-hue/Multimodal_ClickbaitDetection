
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from transformers import RobertaModel, RobertaTokenizer
from PIL import Image
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, classification_report, confusion_matrix,
    roc_auc_score
)
import os
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}\n")


class MultimodalDataset(Dataset):
    def __init__(self, csv_path, tokenizer, img_transform=None, max_length=128):
        self.df = pd.read_csv(csv_path)
        self.tokenizer = tokenizer
        self.img_transform = img_transform
        self.max_length = max_length
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        img_path = row['image_path']
        try:
            img = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            img = Image.new('RGB', (224, 224), color='black')
        
        if self.img_transform:
            img = self.img_transform(img)
        
        text = str(row['ad_text']) if pd.notna(row['ad_text']) else ""
        text_encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        label = row['final_label']
        
        return {
            'image': img,
            'input_ids': text_encoding['input_ids'].squeeze(0),
            'attention_mask': text_encoding['attention_mask'].squeeze(0),
            'label': torch.tensor(label, dtype=torch.float)
        }


class RoBERTaEfficientNetFusion(nn.Module):
    def __init__(self, freeze_encoders=False, dropout=0.3):
        super().__init__()
        
        self.text_encoder = RobertaModel.from_pretrained('roberta-base')
        text_dim = 768
        
        self.image_encoder = models.efficientnet_b0(pretrained=True)
        self.image_encoder.classifier = nn.Identity()
        img_dim = 1280
        
        if freeze_encoders:
            for param in self.text_encoder.parameters():
                param.requires_grad = False
            for param in self.image_encoder.parameters():
                param.requires_grad = False
        
        self.text_projection = nn.Sequential(
            nn.Linear(text_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.image_projection = nn.Sequential(
            nn.Linear(img_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.fusion_network = nn.Sequential(
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(128, 1)
        )
        
    def forward(self, input_ids, attention_mask, image):
        text_outputs = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        text_features = text_outputs.last_hidden_state[:, 0, :]  # [CLS] token
        text_projected = self.text_projection(text_features)
        
        image_features = self.image_encoder(image)
        image_projected = self.image_projection(image_features)
        
        combined = torch.cat([text_projected, image_projected], dim=1)
        logits = self.fusion_network(combined)
        
        return logits.squeeze(-1)


def get_test_transforms():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


def run_inference(model, data_loader):
    model.eval()
    all_preds = []
    all_probs = []
    all_labels = []
    
    print(f"Running inference on {len(data_loader.dataset)} samples...")
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc='Processing'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            
            logits = model(input_ids, attention_mask, images)
            
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).long()
            
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    return np.array(all_preds), np.array(all_probs), np.array(all_labels)


def calculate_all_metrics(y_true, y_pred, y_probs):
    metrics = {}
    
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    
    metrics['precision_binary'] = precision_score(y_true, y_pred, average='binary', zero_division=0)
    metrics['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['precision_weighted'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    
    metrics['recall_binary'] = recall_score(y_true, y_pred, average='binary', zero_division=0)
    metrics['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['recall_weighted'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    
    metrics['f1_binary'] = f1_score(y_true, y_pred, average='binary', zero_division=0)
    metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['f1_weighted'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    
    metrics['precision_not_clickbait'] = precision_per_class[0]
    metrics['precision_clickbait'] = precision_per_class[1] if len(precision_per_class) > 1 else 0.0
    metrics['recall_not_clickbait'] = recall_per_class[0]
    metrics['recall_clickbait'] = recall_per_class[1] if len(recall_per_class) > 1 else 0.0
    metrics['f1_not_clickbait'] = f1_per_class[0]
    metrics['f1_clickbait'] = f1_per_class[1] if len(f1_per_class) > 1 else 0.0
    
    try:
        metrics['auc_roc'] = roc_auc_score(y_true, y_probs)
    except:
        metrics['auc_roc'] = 0.0
    
    metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)
    
    cm = metrics['confusion_matrix']
    tn, fp, fn, tp = cm.ravel()
    metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    metrics['tn'] = tn
    metrics['fp'] = fp
    metrics['fn'] = fn
    metrics['tp'] = tp
    
    return metrics


def print_comprehensive_metrics(metrics, model_name):
    print(f"{model_name.upper()} - EVALUATION METRICS")
        
    print(f"   Accuracy:           {metrics['accuracy']:.4f}")
    print(f"  F1-Binary:          {metrics['f1_binary']:.4f}")
    print(f"   F1-Macro:           {metrics['f1_macro']:.4f}")
    print(f"  F1-Weighted:        {metrics['f1_weighted']:.4f}")
    print(f"  AUC-ROC:            {metrics['auc_roc']:.4f}")
    
    
    print(f"\n PRECISION:")
    print(f"   Binary:             {metrics['precision_binary']:.4f}")
    print(f"  Macro:              {metrics['precision_macro']:.4f}")
    print(f"   Weighted:           {metrics['precision_weighted']:.4f}") 
    print(f"\nRECALL:")
    print(f"  Binary:             {metrics['recall_binary']:.4f}")
    print(f"   Macro:              {metrics['recall_macro']:.4f}")
    print(f"   Weighted:           {metrics['recall_weighted']:.4f}")
    
    print(f"\n PER-CLASS METRICS:")
    print(f"  {'Class':<20} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
  
    print(f"  {'NOT-CLICKBAIT':<20} {metrics['precision_not_clickbait']:<12.4f} "
          f"{metrics['recall_not_clickbait']:<12.4f} {metrics['f1_not_clickbait']:<12.4f}")
    print(f"  {'CLICKBAIT':<20} {metrics['precision_clickbait']:<12.4f} "
          f"{metrics['recall_clickbait']:<12.4f} {metrics['f1_clickbait']:<12.4f}")
    
    
    cm = metrics['confusion_matrix']
    print(f"\nCONFUSION MATRIX:")
    print(f"                    Predicted")
    print(f"                NOT-CB    CLICKBAIT")
    print(f"  Actual NOT-CB    {cm[0][0]:<9} {cm[0][1]:<9}")
    print(f"  Actual CB        {cm[1][0]:<9} {cm[1][1]:<9}")
    
    print(f"\nDETAILED METRICS:")
    print(f"  ├─ True Positives:     {metrics['tp']}")
    print(f"  ├─ True Negatives:     {metrics['tn']}")
    print(f"  ├─ False Positives:    {metrics['fp']}")
    print(f"  ├─ False Negatives:    {metrics['fn']}")
    print(f"  └─ Specificity:        {metrics['specificity']:.4f}")
    


def main():
    print("RoBERTa-EFFICIENTNET MODELS INFERENCE")
    
    BATCH_SIZE = 32
    DATA_DIR = 'dataset_splits'
    TEST_CSV = os.path.join(DATA_DIR, 'test_data.csv')
    
    print("\n Loading test data...")
    test_df = pd.read_csv(TEST_CSV)
    print(f" Test samples: {len(test_df)}")
    
    
    class_dist = test_df['final_label'].value_counts()
    print(f" Test Set Class Distribution:")
    print(f"  NOT-CLICKBAIT (0): {class_dist.get(0, 0)} ({class_dist.get(0, 0)/len(test_df)*100:.2f}%)")
    print(f"   CLICKBAIT (1):     {class_dist.get(1, 0)} ({class_dist.get(1, 0)/len(test_df)*100:.2f}%)")
    
    
    print(f"\nLoading RoBERTa tokenizer...")
    tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
    print("Tokenizer loaded")
    
    print(f"\n Creating test dataset...")
    test_dataset = MultimodalDataset(TEST_CSV, tokenizer, get_test_transforms())
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    print("Dataset created")
    
    
    all_results = []
    
    print("FINE-TUNED MODEL (roberta_efficientnet_finetuned_best.pth)")
    
    try:
        print("\nLoading fine-tuned model...")
        model_finetuned = RoBERTaEfficientNetFusion(freeze_encoders=False).to(device)
        model_finetuned.load_state_dict(
            torch.load('roberta_efficientnet_finetuned_best.pth', map_location=device)
        )
        model_finetuned.eval()
        print("Model loaded successfully")
        
        print("\n Running inference...")
        ft_preds, ft_probs, ft_labels = run_inference(model_finetuned, test_loader)
        print("Inference complete")
        
        ft_metrics = calculate_all_metrics(ft_labels, ft_preds, ft_probs)
        print_comprehensive_metrics(ft_metrics, "Fine-Tuned Model")
        
        all_results.append({
            'Model': 'RoBERTa-EfficientNet (Fine-tuned)',
            'Accuracy': ft_metrics['accuracy'],
            'Precision_Binary': ft_metrics['precision_binary'],
            'Recall_Binary': ft_metrics['recall_binary'],
            'F1_Binary': ft_metrics['f1_binary'],
            'F1_Macro': ft_metrics['f1_macro'],
            'F1_Weighted': ft_metrics['f1_weighted'],
            'Precision_Macro': ft_metrics['precision_macro'],
            'Recall_Macro': ft_metrics['recall_macro'],
            'AUC_ROC': ft_metrics['auc_roc'],
            'Specificity': ft_metrics['specificity']
        })
        
        del model_finetuned
        torch.cuda.empty_cache()
        
    except FileNotFoundError:
        print("\nERROR: roberta_efficientnet_finetuned_best.pth not found!")
        print("   Please train the fine-tuned model first.")
    except Exception as e:
        print(f"\nERROR in fine-tuned model inference: {str(e)}")
    print("PRETRAINED MODEL (roberta_efficientnet_pretrained_best.pth)")
    
    try:
        print("\n Loading pretrained model...")
        model_pretrained = RoBERTaEfficientNetFusion(freeze_encoders=True).to(device)
        model_pretrained.load_state_dict(
            torch.load('roberta_efficientnet_pretrained_best.pth', map_location=device)
        )
        model_pretrained.eval()
        print("Model loaded successfully")
        
        
        print("\n Running inference...")
        pt_preds, pt_probs, pt_labels = run_inference(model_pretrained, test_loader)
        print("Inference complete")
        
       
        pt_metrics = calculate_all_metrics(pt_labels, pt_preds, pt_probs)
        print_comprehensive_metrics(pt_metrics, "Pretrained Model")
        all_results.append({
            'Model': 'RoBERTa-EfficientNet (Pretrained)',
            'Accuracy': pt_metrics['accuracy'],
            'Precision_Binary': pt_metrics['precision_binary'],
            'Recall_Binary': pt_metrics['recall_binary'],
            'F1_Binary': pt_metrics['f1_binary'],
            'F1_Macro': pt_metrics['f1_macro'],
            'F1_Weighted': pt_metrics['f1_weighted'],
            'Precision_Macro': pt_metrics['precision_macro'],
            'Recall_Macro': pt_metrics['recall_macro'],
            'AUC_ROC': pt_metrics['auc_roc'],
            'Specificity': pt_metrics['specificity']
        })
        
        # Clean up memory
        del model_pretrained
        torch.cuda.empty_cache()
        
    except FileNotFoundError:
        print("\n ERROR: roberta_efficientnet_pretrained_best.pth not found!")
        print("   Please train the pretrained model first.")
    except Exception as e:
        print(f"\nERROR in pretrained model inference: {str(e)}")
    
    if len(all_results) > 0:
        print("MODEL COMPARISON SUMMARY")
        
        results_df = pd.DataFrame(all_results)
        print("\n" + results_df.to_string(index=False))
        
        output_file = 'roberta_efficientnet_inference_results.csv'
        results_df.to_csv(output_file, index=False)
        print(f"\n Results saved to: {output_file}")
        
        if len(results_df) > 1:
            print("\n PERFORMANCE COMPARISON:")
            print(f"  {'Metric':<20} {'Fine-tuned':<15} {'Pretrained':<15} {'Difference':<15}")
            
            key_metrics = ['Accuracy', 'F1_Binary', 'F1_Macro', 'Precision_Binary', 'Recall_Binary']
            for metric in key_metrics:
                ft_val = results_df.loc[0, metric]
                pt_val = results_df.loc[1, metric]
                diff = ft_val - pt_val
                symbol = "↑" if diff > 0 else "↓" if diff < 0 else "="
                print(f"  {metric:<20} {ft_val:<15.4f} {pt_val:<15.4f} {symbol} {abs(diff):.4f}")
            
            best_model_idx = results_df['F1_Macro'].idxmax()
            best_model_name = results_df.loc[best_model_idx, 'Model']
            best_f1 = results_df.loc[best_model_idx, 'F1_Macro']
            print(f"\n Best Model: {best_model_name}")
            print(f"   F1-Macro: {best_f1:.4f}")
    

if __name__ == "__main__":
    main()