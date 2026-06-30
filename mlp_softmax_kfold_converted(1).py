
# ======================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import auc, precision_recall_curve, roc_curve, roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold

np.random.seed(42)
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

# Training Constants
N_FOLDS = 5
EPOCHS = 30
LR = 0.005
BATCH_SIZE = 512
PATIENCE = 5
IMBALANCE_RATIO = 0.00172  # 0.172% positive class in test set
HIDDEN_UNITS = (64, 32)

# Regularization Constants
DROPOUT_RATE = 0.2
L2_LAMBDA = 0.01
CLASS_WEIGHTS = {0: 1.0, 1: 2.0}


# ======================================================================
train_df = pd.read_csv('train_smote.csv')
test_df = pd.read_csv('test_smote.csv')

print(f"Train dataset shape: {train_df.shape}")
print(f"Test dataset shape:  {test_df.shape}")


# ======================================================================
x_train_full = train_df.drop(columns=['Class']).to_numpy(dtype=np.float64)
y_train_full = train_df['Class'].to_numpy(dtype=np.float64)
x_test = test_df.drop(columns=['Class']).to_numpy(dtype=np.float64)
y_test = test_df['Class'].to_numpy(dtype=np.float64)

print(f"Features: {x_train_full.shape[1]}")


# ======================================================================
def leaky_relu(z, slope=0.01):
    return np.where(z > 0.0, z, slope * z)

def leaky_relu_derivative(z, slope=0.01):
    return np.where(z > 0.0, 1.0, slope)

def softmax(z):
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

def one_hot(y):
    return np.eye(2)[y.astype(int)]

def cross_entropy_loss(y_true_oh, probs, sample_weights=None, layers=None, l2_lambda=0.0):
    m = y_true_oh.shape[0]
    if sample_weights is None:
        sample_weights = np.ones(m)
        
    ce_loss = -np.sum(sample_weights[:, np.newaxis] * y_true_oh * np.log(probs + 1e-12), axis=1)
    loss = np.mean(ce_loss)
    
    if l2_lambda > 0 and layers is not None:
        l2_penalty = 0.0
        for layer in layers:
            l2_penalty += np.sum(layer['W'] ** 2)
        loss += (l2_lambda / (2 * m)) * l2_penalty
        
    return loss

def downsample_validation(y_val_raw, imbalance_ratio, seed):
    neg_idx = np.where(y_val_raw == 0)[0]
    pos_idx = np.where(y_val_raw == 1)[0]
    neg_count = len(neg_idx)
    pos_needed = int(round(imbalance_ratio * neg_count / (1.0 - imbalance_ratio)))
    rng = np.random.default_rng(seed)
    selected_pos = rng.choice(pos_idx, size=pos_needed, replace=False)
    indices = np.concatenate([neg_idx, selected_pos])
    rng.shuffle(indices)
    return indices


# ======================================================================
class SoftmaxMLP:
    def __init__(self, input_dim, hidden_units, dropout_rate=0.0, l2_lambda=0.0, seed=42):
        self.rng = np.random.default_rng(seed)
        self.dropout_rate = dropout_rate
        self.l2_lambda = l2_lambda
        self.layers = []
        layer_sizes = [input_dim] + list(hidden_units) + [2]
        
        for i in range(len(layer_sizes) - 1):
            curr_dim = layer_sizes[i]
            next_dim = layer_sizes[i+1]
            limit = np.sqrt(2.0 / curr_dim) if i < len(layer_sizes) - 2 else np.sqrt(1.0 / curr_dim)
            self.layers.append({
                'W': self.rng.normal(0.0, limit, size=(curr_dim, next_dim)),
                'b': np.zeros((1, next_dim), dtype=np.float64)
            })
            
        self.tuned_threshold = 0.5
        self.best_epoch = 1

    def forward(self, X, is_training=False):
        activations = [X]
        pre_activations = []
        dropout_masks = []
        A = X
        for i, layer in enumerate(self.layers):
            Z = A @ layer['W'] + layer['b']
            pre_activations.append(Z)
            
            if i == len(self.layers) - 1:
                A = softmax(Z)
            else:
                A = leaky_relu(Z)
                if is_training and self.dropout_rate > 0.0:
                    mask = (self.rng.random(A.shape) > self.dropout_rate).astype(np.float64) / (1.0 - self.dropout_rate)
                    A = A * mask
                    dropout_masks.append(mask)
                else:
                    dropout_masks.append(np.ones_like(A))
                    
            activations.append(A)
        return activations, pre_activations, dropout_masks

    def predict_proba_class1(self, X):
        activations, _, _ = self.forward(X, is_training=False)
        return activations[-1][:, 1]

    def backward(self, activations, pre_activations, dropout_masks, y_oh, sample_weights):
        m = y_oh.shape[0]
        gradients = [{'dW': np.zeros_like(l['W']), 'db': np.zeros_like(l['b'])} for l in self.layers]
        dZ = (activations[-1] - y_oh) * sample_weights[:, np.newaxis]
        
        for i in reversed(range(len(self.layers))):
            A_prev = activations[i]
            dW = (A_prev.T @ dZ) / m
            if self.l2_lambda > 0.0:
                dW += (self.l2_lambda / m) * self.layers[i]['W']
                
            gradients[i]['dW'] = dW
            gradients[i]['db'] = np.mean(dZ, axis=0, keepdims=True)
            
            if i > 0:
                W_curr = self.layers[i]['W']
                dA_prev = dZ @ W_curr.T
                if self.dropout_rate > 0.0:
                    dA_prev = dA_prev * dropout_masks[i-1]
                Z_prev = pre_activations[i-1]
                dZ = dA_prev * leaky_relu_derivative(Z_prev)
                
        return gradients

    def get_weights_copy(self):
        return [{'W': l['W'].copy(), 'b': l['b'].copy()} for l in self.layers]

    def train(self, X_train, y_train, sample_weights, X_val, y_val, lr=0.01, batch_size=512, epochs=30, patience=5, verbose=True):
        m = X_train.shape[0]
        y_train_oh = one_hot(y_train)
        adam_state = [{'mW': np.zeros_like(l['W']), 'vW': np.zeros_like(l['W']),
                       'mb': np.zeros_like(l['b']), 'vb': np.zeros_like(l['b'])} for l in self.layers]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        
        history = []
        best_val_f1 = -1.0
        best_weights = self.get_weights_copy()
        best_threshold = 0.5
        best_epoch = 1
        stale_epochs = 0
        
        for epoch in range(1, epochs + 1):
            indices = np.random.permutation(m)
            epoch_losses = []
            
            for start in range(0, m, batch_size):
                batch_idx = indices[start:start+batch_size]
                xb = X_train[batch_idx]
                yb = y_train_oh[batch_idx]
                wb = sample_weights[batch_idx]
                
                activations, pre_activations, dropout_masks = self.forward(xb, is_training=True)
                probs = activations[-1]
                loss = cross_entropy_loss(yb, probs, sample_weights=wb, layers=self.layers, l2_lambda=self.l2_lambda)
                epoch_losses.append(loss)
                
                gradients = self.backward(activations, pre_activations, dropout_masks, yb, wb)
                
                step += 1
                for i, layer in enumerate(self.layers):
                    grad = gradients[i]
                    state = adam_state[i]
                    
                    state['mW'] = beta1 * state['mW'] + (1 - beta1) * grad['dW']
                    state['vW'] = beta2 * state['vW'] + (1 - beta2) * (grad['dW']**2)
                    state['mb'] = beta1 * state['mb'] + (1 - beta1) * grad['db']
                    state['vb'] = beta2 * state['vb'] + (1 - beta2) * (grad['db']**2)
                    
                    mW_hat = state['mW'] / (1 - beta1**step)
                    vW_hat = state['vW'] / (1 - beta2**step)
                    mb_hat = state['mb'] / (1 - beta1**step)
                    vb_hat = state['vb'] / (1 - beta2**step)
                    
                    layer['W'] -= lr * mW_hat / (np.sqrt(vW_hat) + eps)
                    layer['b'] -= lr * mb_hat / (np.sqrt(vb_hat) + eps)
            
            train_loss = float(np.mean(epoch_losses))
            val_probs = self.predict_proba_class1(X_val)
            val_loss = cross_entropy_loss(one_hot(y_val), self.forward(X_val, is_training=False)[0][-1])
            
            best_epoch_f1 = -1.0
            best_epoch_thresh = 0.5
            for thresh in np.arange(0.01, 1.00, 0.01):
                preds = (val_probs >= thresh).astype(int)
                tp = np.sum((y_val == 1) & (preds == 1))
                fp = np.sum((y_val == 0) & (preds == 1))
                fn = np.sum((y_val == 1) & (preds == 0))
                prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
                if f1 > best_epoch_f1:
                    best_epoch_f1 = f1
                    best_epoch_thresh = thresh
            
            history.append({
                'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss,
                'val_f1': best_epoch_f1, 'val_threshold': best_epoch_thresh
            })
            
            if verbose:
                print(f"  Epoch {epoch:02d}/{epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | Val F1: {best_epoch_f1:.4f} @ Thresh {best_epoch_thresh:.2f}")
            
            if best_epoch_f1 > best_val_f1:
                best_val_f1 = best_epoch_f1
                best_weights = self.get_weights_copy()
                best_threshold = best_epoch_thresh
                best_epoch = epoch
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    if verbose:
                        print(f"  Early stopping at epoch {epoch}. Best Val F1: {best_val_f1:.4f} at epoch {best_epoch:02d}")
                    break
        
        self.layers = best_weights
        self.tuned_threshold = best_threshold
        self.best_epoch = best_epoch
        return pd.DataFrame(history)


# ======================================================================
kf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

fold_models = []
fold_scalers = []
fold_histories = []
fold_thresholds = []
fold_val_f1s = []
fold_test_probs = []

for fold, (train_idx, val_idx) in enumerate(kf.split(x_train_full, y_train_full)):
    print(f"\n{'='*60}")
    print(f"FOLD {fold+1}/{N_FOLDS}")
    print(f"{'='*60}")
    
    x_tr = x_train_full[train_idx]
    y_tr = y_train_full[train_idx]
    x_val_raw = x_train_full[val_idx]
    y_val_raw = y_train_full[val_idx]
    
    # Apply class weights to training data
    sample_weights = np.where(y_tr == 1, CLASS_WEIGHTS[1], CLASS_WEIGHTS[0])
    
    ds_indices = downsample_validation(y_val_raw, IMBALANCE_RATIO, seed=42+fold)
    x_val = x_val_raw[ds_indices]
    y_val = y_val_raw[ds_indices]
    print(f"  Train: {len(x_tr)} | Val (downsampled): {len(x_val)} (Class 1: {int(np.sum(y_val))})")
    
    mean = x_tr.mean(axis=0)
    std = x_tr.std(axis=0)
    std[std == 0] = 1.0
    fold_scalers.append((mean, std))
    
    x_tr_s = (x_tr - mean) / std
    x_val_s = (x_val - mean) / std
    x_test_s = (x_test - mean) / std
    
    model = SoftmaxMLP(input_dim=x_tr_s.shape[1], hidden_units=HIDDEN_UNITS, dropout_rate=DROPOUT_RATE, l2_lambda=L2_LAMBDA)
    history = model.train(x_tr_s, y_tr, sample_weights, x_val_s, y_val,
                          lr=LR, batch_size=BATCH_SIZE, epochs=EPOCHS, patience=PATIENCE)
    
    fold_models.append(model)
    fold_histories.append(history)
    fold_thresholds.append(model.tuned_threshold)
    fold_val_f1s.append(history['val_f1'].max())
    
    test_probs = model.predict_proba_class1(x_test_s)
    fold_test_probs.append(test_probs)
    
    print(f"  Best Epoch: {model.best_epoch:02d} | Best Val F1: {history['val_f1'].max():.4f} | Threshold: {model.tuned_threshold:.2f}")

print(f"\n{'='*60}")
print(f"K-Fold Training Complete!")
print(f"{'='*60}")


# ======================================================================
fold_summary = pd.DataFrame({
    'Fold': [f'Fold {i+1}' for i in range(N_FOLDS)],
    'Best Epoch': [m.best_epoch for m in fold_models],
    'Val F1-Score': fold_val_f1s,
    'Tuned Threshold': fold_thresholds
})
print(fold_summary.to_string(index=False))
print(f"\nMean Val F1:     {np.mean(fold_val_f1s):.4f} +/- {np.std(fold_val_f1s):.4f}")
print(f"Mean Threshold:  {np.mean(fold_thresholds):.4f}")


# ======================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0', '#F44336']

for i, h in enumerate(fold_histories):
    ax1.plot(h['epoch'], h['train_loss'], color=colors[i], linewidth=1.5, label=f'Fold {i+1}')
    ax1.plot(h['epoch'], h['val_loss'], color=colors[i], linewidth=1.5, linestyle='--')
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Cross-Entropy Loss', fontsize=12)
ax1.set_title('Loss Curves (Solid=Train, Dashed=Val)', fontsize=13, fontweight='bold')
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)

for i, h in enumerate(fold_histories):
    ax2.plot(h['epoch'], h['val_f1'], color=colors[i], linewidth=2, label=f'Fold {i+1}')
ax2.set_xlabel('Epoch', fontsize=12)
ax2.set_ylabel('Validation F1-Score', fontsize=12)
ax2.set_title('Validation F1-Score per Epoch', fontsize=13, fontweight='bold')
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# ======================================================================
avg_test_probs = np.mean(fold_test_probs, axis=0)
avg_threshold = np.mean(fold_thresholds)

def print_report(y_true, probabilities, threshold, name="Model"):
    preds = (probabilities >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds)
    tp, fp, fn, tn = cm[1, 1], cm[0, 1], cm[1, 0], cm[0, 0]
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / len(y_true)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    roc_auc = roc_auc_score(y_true, probabilities)
    p_c, r_c, _ = precision_recall_curve(y_true, probabilities)
    pr_auc = auc(r_c, p_c)
    
    print(f"=== {name} (Threshold = {threshold:.4f}) ===")
    print(f"Accuracy:    {accuracy:.4f}")
    print(f"Precision:   {precision:.4f}")
    print(f"Recall:      {recall:.4f}")
    print(f"F1-Score:    {f1:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"ROC AUC:     {roc_auc:.4f}")
    print(f"PR AUC:      {pr_auc:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"  TP={tp:5d} | FP={fp:5d}")
    print(f"  FN={fn:5d} | TN={tn:5d}\n")
    return cm, precision, recall, f1

print("--- Default Threshold ---")
_, _, _, _ = print_report(y_test, avg_test_probs, 0.50, name="Ensemble MLP (Default)")

print("--- Tuned Threshold ---")
cm_best, prec_best, rec_best, f1_best = print_report(y_test, avg_test_probs, avg_threshold, name="Ensemble MLP (Tuned)")


# ======================================================================
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm_best, interpolation='nearest', cmap=plt.cm.Blues)
ax.figure.colorbar(im, ax=ax)
ax.set(
    xticks=np.arange(cm_best.shape[1]), yticks=np.arange(cm_best.shape[0]),
    xticklabels=['Non-Fraud', 'Fraud'], yticklabels=['Non-Fraud', 'Fraud'],
    title=f'Ensemble Confusion Matrix (Threshold = {avg_threshold:.4f})',
    ylabel='True Label', xlabel='Predicted Label'
)
thresh_cm = cm_best.max() / 2.
for i in range(cm_best.shape[0]):
    for j in range(cm_best.shape[1]):
        ax.text(j, i, format(cm_best[i, j], 'd'),
                ha='center', va='center',
                color='white' if cm_best[i, j] > thresh_cm else 'black')
plt.tight_layout()
plt.show()


# ======================================================================
fpr, tpr, _ = roc_curve(y_test, avg_test_probs)
p_curve, r_curve, _ = precision_recall_curve(y_test, avg_test_probs)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
ax1.plot(fpr, tpr, label=f'ROC (AUC = {roc_auc_score(y_test, avg_test_probs):.4f})', color='steelblue', linewidth=2.5)
ax1.plot([0, 1], [0, 1], 'k--', alpha=0.5)
ax1.set_xlabel('False Positive Rate', fontsize=12)
ax1.set_ylabel('True Positive Rate', fontsize=12)
ax1.set_title('ROC Curve (5-Fold Ensemble)', fontsize=13, fontweight='bold')
ax1.legend(fontsize=10, loc='lower right')
ax1.grid(True, alpha=0.3)

ax2.plot(r_curve, p_curve, label=f'PR (AUC = {auc(r_curve, p_curve):.4f})', color='teal', linewidth=2.5)
ax2.scatter(rec_best, prec_best, color='crimson', zorder=5, s=80, label=f'Operating Point (F1={f1_best:.4f})')
ax2.set_xlabel('Recall', fontsize=12)
ax2.set_ylabel('Precision', fontsize=12)
ax2.set_title('Precision-Recall Curve (5-Fold Ensemble)', fontsize=13, fontweight='bold')
ax2.legend(fontsize=10, loc='lower left')
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
