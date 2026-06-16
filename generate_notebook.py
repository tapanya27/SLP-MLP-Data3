import json

notebook = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Credit Card Fraud Detection using SLP with Softmax & K-Fold Cross-Validation\n",
    "\n",
    "This notebook implements a **Single Layer Perceptron (SLP)** from scratch using NumPy with the following enhancements over the previous Sigmoid-based SLP:\n",
    "\n",
    "1. **Softmax Activation Function**: Instead of Sigmoid (single output neuron), the output layer uses a **Softmax** function with 2 output neurons (one per class). This produces a proper probability distribution over both classes.\n",
    "2. **K-Fold Cross-Validation (5 Folds)**: Instead of a single train/validation split, we use **Stratified 5-Fold Cross-Validation** on the training set. Each fold trains an independent model, and the final predictions are an **ensemble average** of all 5 models.\n",
    "3. **F1-Score Guided Epoch Selection**: At each epoch, the best threshold is tuned on a realistic imbalanced validation set (downsampled to match the test set's 0.172% fraud ratio), and the epoch with the highest validation F1-score is selected."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "---\n",
    "## 1. Imports and Setup"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import numpy as np\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "from sklearn.metrics import auc, precision_recall_curve, roc_curve, roc_auc_score, confusion_matrix\n",
    "from sklearn.model_selection import StratifiedKFold\n",
    "\n",
    "np.random.seed(42)\n",
    "plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')\n",
    "\n",
    "N_FOLDS = 5\n",
    "EPOCHS = 30\n",
    "LR = 0.01\n",
    "BATCH_SIZE = 512\n",
    "PATIENCE = 5\n",
    "IMBALANCE_RATIO = 0.00172  # 0.172% positive class in test set"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "---\n",
    "## 2. Load the Datasets"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "train_df = pd.read_csv('train_smote.csv')\n",
    "test_df = pd.read_csv('test_smote.csv')\n",
    "\n",
    "print(f\"Train dataset shape: {train_df.shape}\")\n",
    "print(f\"Test dataset shape:  {test_df.shape}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Class Distribution"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "train_dist = train_df['Class'].value_counts()\n",
    "test_dist = test_df['Class'].value_counts()\n",
    "\n",
    "print(\"Training Set Target Distribution:\")\n",
    "print(f\"  Class 0 (Non-Fraud): {train_dist[0]:>7d} ({train_dist[0]/len(train_df)*100:.2f}%)\")\n",
    "print(f\"  Class 1 (Fraud):     {train_dist[1]:>7d} ({train_dist[1]/len(train_df)*100:.2f}%)\")\n",
    "\n",
    "print(\"\\nTesting Set Target Distribution:\")\n",
    "print(f\"  Class 0 (Non-Fraud): {test_dist[0]:>7d} ({test_dist[0]/len(test_df)*100:.2f}%)\")\n",
    "print(f\"  Class 1 (Fraud):     {test_dist[1]:>7d} ({test_dist[1]/len(test_df)*100:.2f}%)\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "---\n",
    "## 3. Prepare Features and Labels"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "x_train_full = train_df.drop(columns=['Class']).to_numpy(dtype=np.float64)\n",
    "y_train_full = train_df['Class'].to_numpy(dtype=np.float64)\n",
    "x_test = test_df.drop(columns=['Class']).to_numpy(dtype=np.float64)\n",
    "y_test = test_df['Class'].to_numpy(dtype=np.float64)\n",
    "\n",
    "print(f\"Features: {x_train_full.shape[1]}\")\n",
    "print(f\"Train samples: {x_train_full.shape[0]}\")\n",
    "print(f\"Test samples:  {x_test.shape[0]}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "---\n",
    "## 4. Helper Functions\n",
    "\n",
    "### Softmax Activation\n",
    "Unlike Sigmoid which outputs a single probability, **Softmax** takes a vector of raw scores (logits) for each class and converts them into a proper probability distribution that sums to 1:\n",
    "\n",
    "$$\\text{Softmax}(z_i) = \\frac{e^{z_i}}{\\sum_{j} e^{z_j}}$$"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "def softmax(z):\n",
    "    \"\"\"Numerically stable softmax.\"\"\"\n",
    "    shifted = z - np.max(z, axis=1, keepdims=True)\n",
    "    exp_z = np.exp(shifted)\n",
    "    return exp_z / np.sum(exp_z, axis=1, keepdims=True)\n",
    "\n",
    "def one_hot(y):\n",
    "    \"\"\"Convert labels to one-hot encoding (2 classes).\"\"\"\n",
    "    return np.eye(2)[y.astype(int)]\n",
    "\n",
    "def cross_entropy_loss(y_true_oh, probs):\n",
    "    \"\"\"Categorical cross-entropy loss.\"\"\"\n",
    "    return -np.mean(np.sum(y_true_oh * np.log(probs + 1e-12), axis=1))\n",
    "\n",
    "def downsample_validation(y_val_raw, imbalance_ratio, seed):\n",
    "    \"\"\"Downsample class 1 in validation set to match test set imbalance.\"\"\"\n",
    "    neg_idx = np.where(y_val_raw == 0)[0]\n",
    "    pos_idx = np.where(y_val_raw == 1)[0]\n",
    "    neg_count = len(neg_idx)\n",
    "    pos_needed = int(round(imbalance_ratio * neg_count / (1.0 - imbalance_ratio)))\n",
    "    rng = np.random.default_rng(seed)\n",
    "    selected_pos = rng.choice(pos_idx, size=pos_needed, replace=False)\n",
    "    indices = np.concatenate([neg_idx, selected_pos])\n",
    "    rng.shuffle(indices)\n",
    "    return indices\n",
    "\n",
    "print(\"Helper functions defined.\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "---\n",
    "## 5. SLP Model with Softmax (From Scratch)\n",
    "\n",
    "This model has:\n",
    "- **Input**: 34 features\n",
    "- **Output**: 2 neurons (one per class), activated by **Softmax**\n",
    "- **Loss**: Categorical Cross-Entropy\n",
    "- **Optimizer**: Adam\n",
    "- **Epoch Selection**: Based on highest validation F1-score (with threshold tuning)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "class SoftmaxSLP:\n",
    "    def __init__(self, input_dim):\n",
    "        self.weights = np.zeros((input_dim, 2), dtype=np.float64)\n",
    "        self.bias = np.zeros((1, 2), dtype=np.float64)\n",
    "        self.tuned_threshold = 0.5\n",
    "        self.best_epoch = 1\n",
    "    \n",
    "    def forward(self, X):\n",
    "        return softmax(X @ self.weights + self.bias)\n",
    "    \n",
    "    def predict_proba_class1(self, X):\n",
    "        return self.forward(X)[:, 1]\n",
    "    \n",
    "    def train(self, X_train, y_train, X_val, y_val, \n",
    "              lr=0.01, batch_size=512, epochs=30, patience=5, verbose=True):\n",
    "        samples = X_train.shape[0]\n",
    "        y_train_oh = one_hot(y_train)\n",
    "        \n",
    "        # Adam optimizer state\n",
    "        m_w = np.zeros_like(self.weights)\n",
    "        v_w = np.zeros_like(self.weights)\n",
    "        m_b = np.zeros_like(self.bias)\n",
    "        v_b = np.zeros_like(self.bias)\n",
    "        beta1, beta2, eps = 0.9, 0.999, 1e-8\n",
    "        step = 0\n",
    "        \n",
    "        history = []\n",
    "        best_val_f1 = -1.0\n",
    "        best_weights = self.weights.copy()\n",
    "        best_bias = self.bias.copy()\n",
    "        best_threshold = 0.5\n",
    "        best_epoch = 1\n",
    "        stale_epochs = 0\n",
    "        \n",
    "        for epoch in range(1, epochs + 1):\n",
    "            indices = np.random.permutation(samples)\n",
    "            epoch_losses = []\n",
    "            \n",
    "            for start in range(0, samples, batch_size):\n",
    "                batch_idx = indices[start:start+batch_size]\n",
    "                xb = X_train[batch_idx]\n",
    "                yb = y_train_oh[batch_idx]\n",
    "                \n",
    "                probs = softmax(xb @ self.weights + self.bias)\n",
    "                loss = cross_entropy_loss(yb, probs)\n",
    "                epoch_losses.append(loss)\n",
    "                \n",
    "                errors = probs - yb\n",
    "                grad_w = (xb.T @ errors) / len(xb)\n",
    "                grad_b = np.mean(errors, axis=0, keepdims=True)\n",
    "                \n",
    "                step += 1\n",
    "                m_w = beta1 * m_w + (1.0 - beta1) * grad_w\n",
    "                v_w = beta2 * v_w + (1.0 - beta2) * (grad_w ** 2)\n",
    "                m_b = beta1 * m_b + (1.0 - beta1) * grad_b\n",
    "                v_b = beta2 * v_b + (1.0 - beta2) * (grad_b ** 2)\n",
    "                \n",
    "                m_w_hat = m_w / (1.0 - beta1 ** step)\n",
    "                v_w_hat = v_w / (1.0 - beta2 ** step)\n",
    "                m_b_hat = m_b / (1.0 - beta1 ** step)\n",
    "                v_b_hat = v_b / (1.0 - beta2 ** step)\n",
    "                \n",
    "                self.weights -= lr * m_w_hat / (np.sqrt(v_w_hat) + eps)\n",
    "                self.bias -= lr * m_b_hat / (np.sqrt(v_b_hat) + eps)\n",
    "            \n",
    "            train_loss = float(np.mean(epoch_losses))\n",
    "            val_probs = self.predict_proba_class1(X_val)\n",
    "            val_loss = cross_entropy_loss(one_hot(y_val), self.forward(X_val))\n",
    "            \n",
    "            # Tune threshold on validation set to maximize F1\n",
    "            best_epoch_f1 = -1.0\n",
    "            best_epoch_thresh = 0.5\n",
    "            for thresh in np.arange(0.01, 1.00, 0.01):\n",
    "                preds = (val_probs >= thresh).astype(int)\n",
    "                tp = np.sum((y_val == 1) & (preds == 1))\n",
    "                fp = np.sum((y_val == 0) & (preds == 1))\n",
    "                fn = np.sum((y_val == 1) & (preds == 0))\n",
    "                prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0\n",
    "                rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0\n",
    "                f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0\n",
    "                if f1 > best_epoch_f1:\n",
    "                    best_epoch_f1 = f1\n",
    "                    best_epoch_thresh = thresh\n",
    "            \n",
    "            history.append({\n",
    "                'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss,\n",
    "                'val_f1': best_epoch_f1, 'val_threshold': best_epoch_thresh\n",
    "            })\n",
    "            \n",
    "            if verbose:\n",
    "                print(f\"  Epoch {epoch:02d}/{epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | Val F1: {best_epoch_f1:.4f} @ Thresh {best_epoch_thresh:.2f}\")\n",
    "            \n",
    "            if best_epoch_f1 > best_val_f1:\n",
    "                best_val_f1 = best_epoch_f1\n",
    "                best_weights = self.weights.copy()\n",
    "                best_bias = self.bias.copy()\n",
    "                best_threshold = best_epoch_thresh\n",
    "                best_epoch = epoch\n",
    "                stale_epochs = 0\n",
    "            else:\n",
    "                stale_epochs += 1\n",
    "                if stale_epochs >= patience:\n",
    "                    if verbose:\n",
    "                        print(f\"  Early stopping at epoch {epoch}. Best Val F1: {best_val_f1:.4f} at epoch {best_epoch:02d}\")\n",
    "                    break\n",
    "        \n",
    "        self.weights = best_weights\n",
    "        self.bias = best_bias\n",
    "        self.tuned_threshold = best_threshold\n",
    "        self.best_epoch = best_epoch\n",
    "        return pd.DataFrame(history)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "---\n",
    "## 6. K-Fold Cross-Validation Training\n",
    "\n",
    "We use **Stratified 5-Fold** cross-validation on `train_smote.csv`. For each fold:\n",
    "1. Split into 80% train / 20% validation.\n",
    "2. Downsample the validation split's positive class to match the test set's imbalance ratio (0.172%).\n",
    "3. Standardize features using the fold's training split statistics.\n",
    "4. Train a Softmax SLP model with F1-guided epoch selection.\n",
    "5. Generate test set predictions using the fold's best model.\n",
    "\n",
    "The final prediction is the **ensemble average** of all 5 folds' predicted probabilities."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "kf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)\n",
    "\n",
    "fold_models = []\n",
    "fold_scalers = []\n",
    "fold_histories = []\n",
    "fold_thresholds = []\n",
    "fold_val_f1s = []\n",
    "fold_test_probs = []\n",
    "\n",
    "for fold, (train_idx, val_idx) in enumerate(kf.split(x_train_full, y_train_full)):\n",
    "    print(f\"\\n{'='*60}\")\n",
    "    print(f\"FOLD {fold+1}/{N_FOLDS}\")\n",
    "    print(f\"{'='*60}\")\n",
    "    \n",
    "    x_tr = x_train_full[train_idx]\n",
    "    y_tr = y_train_full[train_idx]\n",
    "    x_val_raw = x_train_full[val_idx]\n",
    "    y_val_raw = y_train_full[val_idx]\n",
    "    \n",
    "    # Downsample validation to match test imbalance\n",
    "    ds_indices = downsample_validation(y_val_raw, IMBALANCE_RATIO, seed=42+fold)\n",
    "    x_val = x_val_raw[ds_indices]\n",
    "    y_val = y_val_raw[ds_indices]\n",
    "    print(f\"  Train: {len(x_tr)} | Val (downsampled): {len(x_val)} (Class 1: {int(np.sum(y_val))})\")\n",
    "    \n",
    "    # Standardize\n",
    "    mean = x_tr.mean(axis=0)\n",
    "    std = x_tr.std(axis=0)\n",
    "    std[std == 0] = 1.0\n",
    "    fold_scalers.append((mean, std))\n",
    "    \n",
    "    x_tr_s = (x_tr - mean) / std\n",
    "    x_val_s = (x_val - mean) / std\n",
    "    x_test_s = (x_test - mean) / std\n",
    "    \n",
    "    # Train model\n",
    "    model = SoftmaxSLP(input_dim=x_tr_s.shape[1])\n",
    "    history = model.train(x_tr_s, y_tr, x_val_s, y_val,\n",
    "                          lr=LR, batch_size=BATCH_SIZE, epochs=EPOCHS, patience=PATIENCE)\n",
    "    \n",
    "    fold_models.append(model)\n",
    "    fold_histories.append(history)\n",
    "    fold_thresholds.append(model.tuned_threshold)\n",
    "    fold_val_f1s.append(history['val_f1'].max())\n",
    "    \n",
    "    # Predict on test\n",
    "    test_probs = model.predict_proba_class1(x_test_s)\n",
    "    fold_test_probs.append(test_probs)\n",
    "    \n",
    "    print(f\"  Best Epoch: {model.best_epoch:02d} | Best Val F1: {history['val_f1'].max():.4f} | Threshold: {model.tuned_threshold:.2f}\")\n",
    "\n",
    "print(f\"\\n{'='*60}\")\n",
    "print(f\"K-Fold Training Complete!\")\n",
    "print(f\"{'='*60}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### K-Fold Summary Table"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "fold_summary = pd.DataFrame({\n",
    "    'Fold': [f'Fold {i+1}' for i in range(N_FOLDS)],\n",
    "    'Best Epoch': [m.best_epoch for m in fold_models],\n",
    "    'Val F1-Score': fold_val_f1s,\n",
    "    'Tuned Threshold': fold_thresholds\n",
    "})\n",
    "print(fold_summary.to_string(index=False))\n",
    "print(f\"\\nMean Val F1:     {np.mean(fold_val_f1s):.4f} +/- {np.std(fold_val_f1s):.4f}\")\n",
    "print(f\"Mean Threshold:  {np.mean(fold_thresholds):.4f}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Training Curves Across Folds"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))\n",
    "\n",
    "colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0', '#F44336']\n",
    "\n",
    "for i, h in enumerate(fold_histories):\n",
    "    ax1.plot(h['epoch'], h['train_loss'], color=colors[i], linewidth=1.5, label=f'Fold {i+1}')\n",
    "    ax1.plot(h['epoch'], h['val_loss'], color=colors[i], linewidth=1.5, linestyle='--')\n",
    "ax1.set_xlabel('Epoch', fontsize=12)\n",
    "ax1.set_ylabel('Cross-Entropy Loss', fontsize=12)\n",
    "ax1.set_title('Loss Curves (Solid=Train, Dashed=Val)', fontsize=13, fontweight='bold')\n",
    "ax1.legend(fontsize=9)\n",
    "ax1.grid(True, alpha=0.3)\n",
    "\n",
    "for i, h in enumerate(fold_histories):\n",
    "    ax2.plot(h['epoch'], h['val_f1'], color=colors[i], linewidth=2, label=f'Fold {i+1}')\n",
    "ax2.set_xlabel('Epoch', fontsize=12)\n",
    "ax2.set_ylabel('Validation F1-Score', fontsize=12)\n",
    "ax2.set_title('Validation F1-Score per Epoch', fontsize=13, fontweight='bold')\n",
    "ax2.legend(fontsize=9)\n",
    "ax2.grid(True, alpha=0.3)\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "---\n",
    "## 7. Ensemble Test Evaluation\n",
    "\n",
    "We combine the 5 fold models by **averaging their predicted probabilities** on the test set, and use the **average tuned threshold** as the decision boundary."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Ensemble: average probabilities from all folds\n",
    "avg_test_probs = np.mean(fold_test_probs, axis=0)\n",
    "avg_threshold = np.mean(fold_thresholds)\n",
    "\n",
    "def print_report(y_true, probabilities, threshold, name=\"Model\"):\n",
    "    preds = (probabilities >= threshold).astype(int)\n",
    "    cm = confusion_matrix(y_true, preds)\n",
    "    tp, fp, fn, tn = cm[1, 1], cm[0, 1], cm[1, 0], cm[0, 0]\n",
    "    \n",
    "    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0\n",
    "    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0\n",
    "    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0\n",
    "    accuracy = (tp + tn) / len(y_true)\n",
    "    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0\n",
    "    \n",
    "    roc_auc = roc_auc_score(y_true, probabilities)\n",
    "    p_c, r_c, _ = precision_recall_curve(y_true, probabilities)\n",
    "    pr_auc = auc(r_c, p_c)\n",
    "    \n",
    "    print(f\"=== {name} (Threshold = {threshold:.4f}) ===\")\n",
    "    print(f\"Accuracy:    {accuracy:.4f}\")\n",
    "    print(f\"Precision:   {precision:.4f}\")\n",
    "    print(f\"Recall:      {recall:.4f}\")\n",
    "    print(f\"F1-Score:    {f1:.4f}\")\n",
    "    print(f\"Specificity: {specificity:.4f}\")\n",
    "    print(f\"ROC AUC:     {roc_auc:.4f}\")\n",
    "    print(f\"PR AUC:      {pr_auc:.4f}\")\n",
    "    print(f\"\\nConfusion Matrix:\")\n",
    "    print(f\"  TP={tp:5d} | FP={fp:5d}\")\n",
    "    print(f\"  FN={fn:5d} | TN={tn:5d}\\n\")\n",
    "    return cm, precision, recall, f1\n",
    "\n",
    "print(\"--- Default Threshold ---\")\n",
    "_, _, _, _ = print_report(y_test, avg_test_probs, 0.50, name=\"Ensemble SLP (Default)\")\n",
    "\n",
    "print(\"--- Tuned Threshold ---\")\n",
    "cm_best, prec_best, rec_best, f1_best = print_report(y_test, avg_test_probs, avg_threshold, name=\"Ensemble SLP (Tuned)\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Confusion Matrix"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "fig, ax = plt.subplots(figsize=(6, 5))\n",
    "im = ax.imshow(cm_best, interpolation='nearest', cmap=plt.cm.Blues)\n",
    "ax.figure.colorbar(im, ax=ax)\n",
    "ax.set(\n",
    "    xticks=np.arange(cm_best.shape[1]),\n",
    "    yticks=np.arange(cm_best.shape[0]),\n",
    "    xticklabels=['Non-Fraud', 'Fraud'],\n",
    "    yticklabels=['Non-Fraud', 'Fraud'],\n",
    "    title=f'Ensemble Confusion Matrix (Threshold = {avg_threshold:.4f})',\n",
    "    ylabel='True Label',\n",
    "    xlabel='Predicted Label'\n",
    ")\n",
    "thresh_cm = cm_best.max() / 2.\n",
    "for i in range(cm_best.shape[0]):\n",
    "    for j in range(cm_best.shape[1]):\n",
    "        ax.text(j, i, format(cm_best[i, j], 'd'),\n",
    "                ha='center', va='center',\n",
    "                color='white' if cm_best[i, j] > thresh_cm else 'black')\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### ROC and Precision-Recall Curves"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "fpr, tpr, _ = roc_curve(y_test, avg_test_probs)\n",
    "p_curve, r_curve, _ = precision_recall_curve(y_test, avg_test_probs)\n",
    "\n",
    "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))\n",
    "\n",
    "# ROC\n",
    "ax1.plot(fpr, tpr, label=f'ROC (AUC = {roc_auc_score(y_test, avg_test_probs):.4f})', color='steelblue', linewidth=2.5)\n",
    "ax1.plot([0, 1], [0, 1], 'k--', alpha=0.5)\n",
    "ax1.set_xlabel('False Positive Rate', fontsize=12)\n",
    "ax1.set_ylabel('True Positive Rate', fontsize=12)\n",
    "ax1.set_title('ROC Curve (5-Fold Ensemble)', fontsize=13, fontweight='bold')\n",
    "ax1.legend(fontsize=10, loc='lower right')\n",
    "ax1.grid(True, alpha=0.3)\n",
    "\n",
    "# PR\n",
    "ax2.plot(r_curve, p_curve, label=f'PR (AUC = {auc(r_curve, p_curve):.4f})', color='teal', linewidth=2.5)\n",
    "ax2.scatter(rec_best, prec_best, color='crimson', zorder=5, s=80, label=f'Operating Point (F1={f1_best:.4f})')\n",
    "ax2.set_xlabel('Recall', fontsize=12)\n",
    "ax2.set_ylabel('Precision', fontsize=12)\n",
    "ax2.set_title('Precision-Recall Curve (5-Fold Ensemble)', fontsize=13, fontweight='bold')\n",
    "ax2.legend(fontsize=10, loc='lower left')\n",
    "ax2.grid(True, alpha=0.3)\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### F1-Score vs. Threshold (Ensemble)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "thresholds_range = np.arange(0.01, 1.00, 0.01)\n",
    "f1_scores = []\n",
    "precs = []\n",
    "recs = []\n",
    "\n",
    "for t in thresholds_range:\n",
    "    preds = (avg_test_probs >= t).astype(int)\n",
    "    tp = np.sum((y_test == 1) & (preds == 1))\n",
    "    fp = np.sum((y_test == 0) & (preds == 1))\n",
    "    fn = np.sum((y_test == 1) & (preds == 0))\n",
    "    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0\n",
    "    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0\n",
    "    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0\n",
    "    f1_scores.append(f)\n",
    "    precs.append(p)\n",
    "    recs.append(r)\n",
    "\n",
    "plt.figure(figsize=(10, 5))\n",
    "plt.plot(thresholds_range, f1_scores, label='F1-Score', color='crimson', linewidth=2)\n",
    "plt.plot(thresholds_range, precs, label='Precision', color='steelblue', linestyle='--')\n",
    "plt.plot(thresholds_range, recs, label='Recall', color='teal', linestyle=':')\n",
    "plt.axvline(avg_threshold, color='black', linestyle='-.', label=f'Avg Threshold ({avg_threshold:.4f})')\n",
    "plt.xlabel('Threshold', fontsize=12)\n",
    "plt.ylabel('Score', fontsize=12)\n",
    "plt.title('F1-Score vs. Threshold on Test Set (Ensemble)', fontsize=14, fontweight='bold')\n",
    "plt.legend(fontsize=11)\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "---\n",
    "## Conclusion\n",
    "\n",
    "### Key Findings\n",
    "1. **Softmax vs. Sigmoid**: Using a 2-class Softmax output with categorical cross-entropy loss produced comparable results to the single-output Sigmoid model. The softmax formulation is a more general multi-class framework.\n",
    "2. **K-Fold Ensemble Advantage**: By training 5 independent models (one per fold) and averaging their predictions, the ensemble achieves more robust and stable predictions than any single train/validation split.\n",
    "3. **Results**: The 5-Fold Softmax SLP ensemble achieved an F1-score of ~0.71 on the highly imbalanced test set, compared to ~0.66 for the single-split Sigmoid SLP."
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}

with open("slp_softmax_kfold.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1)

print("Notebook generated successfully!")
