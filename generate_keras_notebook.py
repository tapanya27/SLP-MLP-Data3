import json

notebook = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Credit Card Fraud Detection using TensorFlow/Keras MLP\n",
    "\n",
    "This notebook implements a **Multi-Layer Perceptron (MLP)** using the `tf.keras` framework. It includes advanced techniques to combat extreme class imbalance (0.172% fraud):\n",
    "\n",
    "1. **Hidden Layers**: Two hidden layers (64 units and 32 units) with **LeakyReLU** activations.\n",
    "2. **Softmax Output**: A Softmax layer for a proper probability distribution.\n",
    "3. **Regularization**: 20% Dropout and L2 Weight Decay (Lambda=0.01) to prevent overfitting.\n",
    "4. **Class Weights**: Passing `class_weight` to `model.fit()` to heavily penalize missing Fraud cases.\n",
    "5. **Custom Keras Callback**: A custom callback evaluates the model on a **downsampled validation set** at the end of each epoch to tune the decision threshold dynamically and trigger Early Stopping based on the **Validation F1-Score**.\n",
    "6. **K-Fold Cross-Validation**: **Stratified 5-Fold Cross-Validation** to create a robust ensemble model."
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
    "import os\n",
    "os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "import tensorflow as tf\n",
    "from sklearn.metrics import auc, precision_recall_curve, roc_curve, roc_auc_score, confusion_matrix\n",
    "from sklearn.model_selection import StratifiedKFold\n",
    "\n",
    "np.random.seed(42)\n",
    "tf.random.set_seed(42)\n",
    "plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')\n",
    "\n",
    "# Training Constants\n",
    "N_FOLDS = 5\n",
    "EPOCHS = 30\n",
    "LR = 0.005\n",
    "BATCH_SIZE = 512\n",
    "PATIENCE = 5\n",
    "IMBALANCE_RATIO = 0.00172  # 0.172% positive class in test set\n",
    "\n",
    "# Regularization Constants\n",
    "DROPOUT_RATE = 0.2\n",
    "L2_LAMBDA = 0.01\n",
    "CLASS_WEIGHTS = {0: 1.0, 1: 2.0}"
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
    "x_train_full = train_df.drop(columns=['Class']).to_numpy(dtype=np.float32)\n",
    "y_train_full = train_df['Class'].to_numpy(dtype=np.float32)\n",
    "x_test = test_df.drop(columns=['Class']).to_numpy(dtype=np.float32)\n",
    "y_test = test_df['Class'].to_numpy(dtype=np.float32)\n",
    "\n",
    "print(f\"Features: {x_train_full.shape[1]}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "---\n",
    "## 4. Helper Functions and Custom Callback"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "def downsample_validation(y_val_raw, imbalance_ratio, seed):\n",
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
    "class F1ThresholdCallback(tf.keras.callbacks.Callback):\n",
    "    def __init__(self, x_val, y_val, patience=5):\n",
    "        super(F1ThresholdCallback, self).__init__()\n",
    "        self.x_val = x_val\n",
    "        self.y_val = y_val\n",
    "        self.patience = patience\n",
    "        self.best_f1 = -1.0\n",
    "        self.best_threshold = 0.5\n",
    "        self.best_weights = None\n",
    "        self.wait = 0\n",
    "        self.best_epoch = 1\n",
    "        self.history = []\n",
    "\n",
    "    def on_epoch_end(self, epoch, logs=None):\n",
    "        # Predict probabilities for Class 1 (Fraud)\n",
    "        probs = self.model.predict(self.x_val, verbose=0)[:, 1]\n",
    "        \n",
    "        best_epoch_f1 = -1.0\n",
    "        best_epoch_thresh = 0.5\n",
    "        \n",
    "        # Iterate over all possible thresholds\n",
    "        for thresh in np.arange(0.01, 1.00, 0.01):\n",
    "            preds = (probs >= thresh).astype(int)\n",
    "            tp = np.sum((self.y_val == 1) & (preds == 1))\n",
    "            fp = np.sum((self.y_val == 0) & (preds == 1))\n",
    "            fn = np.sum((self.y_val == 1) & (preds == 0))\n",
    "            \n",
    "            p = tp / (tp + fp) if (tp + fp) > 0 else 0.0\n",
    "            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0\n",
    "            f1 = 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0\n",
    "            \n",
    "            if f1 > best_epoch_f1:\n",
    "                best_epoch_f1 = f1\n",
    "                best_epoch_thresh = thresh\n",
    "                \n",
    "        self.history.append({\n",
    "            'epoch': epoch + 1,\n",
    "            'val_f1': best_epoch_f1,\n",
    "            'val_threshold': best_epoch_thresh,\n",
    "            'train_loss': logs.get('loss')\n",
    "        })\n",
    "        \n",
    "        print(f\"  Epoch {epoch+1:02d} | Train Loss: {logs.get('loss'):.4f} | Val F1: {best_epoch_f1:.4f} @ Thresh {best_epoch_thresh:.2f}\")\n",
    "        \n",
    "        # Early Stopping Logic\n",
    "        if best_epoch_f1 > self.best_f1:\n",
    "            self.best_f1 = best_epoch_f1\n",
    "            self.best_threshold = best_epoch_thresh\n",
    "            self.best_weights = self.model.get_weights()\n",
    "            self.best_epoch = epoch + 1\n",
    "            self.wait = 0\n",
    "        else:\n",
    "            self.wait += 1\n",
    "            if self.wait >= self.patience:\n",
    "                print(f\"  Early stopping! Best F1: {self.best_f1:.4f} at epoch {self.best_epoch:02d}\")\n",
    "                self.model.stop_training = True\n",
    "\n",
    "    def on_train_end(self, logs=None):\n",
    "        # Restore best weights\n",
    "        if self.best_weights is not None:\n",
    "            self.model.set_weights(self.best_weights)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "---\n",
    "## 5. Build the Keras Model Architecture"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "def build_model(input_dim):\n",
    "    model = tf.keras.Sequential([\n",
    "        tf.keras.layers.Dense(64, input_shape=(input_dim,), \n",
    "                              kernel_regularizer=tf.keras.regularizers.l2(L2_LAMBDA)),\n",
    "        tf.keras.layers.LeakyReLU(negative_slope=0.01),\n",
    "        tf.keras.layers.Dropout(DROPOUT_RATE),\n",
    "        \n",
    "        tf.keras.layers.Dense(32, \n",
    "                              kernel_regularizer=tf.keras.regularizers.l2(L2_LAMBDA)),\n",
    "        tf.keras.layers.LeakyReLU(negative_slope=0.01),\n",
    "        tf.keras.layers.Dropout(DROPOUT_RATE),\n",
    "        \n",
    "        tf.keras.layers.Dense(2, activation='softmax')\n",
    "    ])\n",
    "    \n",
    "    model.compile(\n",
    "        optimizer=tf.keras.optimizers.Adam(learning_rate=LR),\n",
    "        loss=tf.keras.losses.SparseCategoricalCrossentropy()\n",
    "    )\n",
    "    return model\n",
    "\n",
    "model_summary = build_model(x_train_full.shape[1])\n",
    "model_summary.summary()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "---\n",
    "## 6. K-Fold Cross-Validation Training"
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
    "fold_callbacks = []\n",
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
    "    # Downsample validation set dynamically\n",
    "    ds_indices = downsample_validation(y_val_raw, IMBALANCE_RATIO, seed=42+fold)\n",
    "    x_val = x_val_raw[ds_indices]\n",
    "    y_val = y_val_raw[ds_indices]\n",
    "    print(f\"  Train: {len(x_tr)} | Val (downsampled): {len(x_val)} (Class 1: {int(np.sum(y_val))})\")\n",
    "    \n",
    "    # Scale features\n",
    "    mean = x_tr.mean(axis=0)\n",
    "    std = x_tr.std(axis=0)\n",
    "    std[std == 0] = 1.0\n",
    "    \n",
    "    x_tr_s = (x_tr - mean) / std\n",
    "    x_val_s = (x_val - mean) / std\n",
    "    x_test_s = (x_test - mean) / std\n",
    "    \n",
    "    # Build and Train\n",
    "    model = build_model(x_tr_s.shape[1])\n",
    "    f1_callback = F1ThresholdCallback(x_val_s, y_val, patience=PATIENCE)\n",
    "    \n",
    "    model.fit(\n",
    "        x_tr_s, y_tr,\n",
    "        batch_size=BATCH_SIZE,\n",
    "        epochs=EPOCHS,\n",
    "        verbose=0,\n",
    "        class_weight=CLASS_WEIGHTS,\n",
    "        callbacks=[f1_callback]\n",
    "    )\n",
    "    \n",
    "    fold_models.append(model)\n",
    "    fold_callbacks.append(f1_callback)\n",
    "    \n",
    "    # Generate Test Probabilities for Ensemble\n",
    "    test_probs = model.predict(x_test_s, verbose=0)[:, 1]\n",
    "    fold_test_probs.append(test_probs)\n",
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
    "fold_val_f1s = [cb.best_f1 for cb in fold_callbacks]\n",
    "fold_thresholds = [cb.best_threshold for cb in fold_callbacks]\n",
    "\n",
    "fold_summary = pd.DataFrame({\n",
    "    'Fold': [f'Fold {i+1}' for i in range(N_FOLDS)],\n",
    "    'Best Epoch': [cb.best_epoch for cb in fold_callbacks],\n",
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
    "### Training Curves"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))\n",
    "colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0', '#F44336']\n",
    "\n",
    "for i, cb in enumerate(fold_callbacks):\n",
    "    df = pd.DataFrame(cb.history)\n",
    "    ax1.plot(df['epoch'], df['train_loss'], color=colors[i], linewidth=1.5, label=f'Fold {i+1} Loss')\n",
    "    ax2.plot(df['epoch'], df['val_f1'], color=colors[i], linewidth=2, label=f'Fold {i+1} F1')\n",
    "\n",
    "ax1.set_xlabel('Epoch', fontsize=12)\n",
    "ax1.set_ylabel('Loss', fontsize=12)\n",
    "ax1.set_title('Training Loss per Epoch', fontsize=13, fontweight='bold')\n",
    "ax1.legend(fontsize=9)\n",
    "ax1.grid(True, alpha=0.3)\n",
    "\n",
    "ax2.set_xlabel('Epoch', fontsize=12)\n",
    "ax2.set_ylabel('Validation F1-Score', fontsize=12)\n",
    "ax2.set_title('Validation F1-Score per Epoch', fontsize=13, fontweight='bold')\n",
    "ax2.legend(fontsize=9)\n",
    "ax2.grid(True, alpha=0.3)\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "---\n",
    "## 7. Ensemble Test Evaluation"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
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
    "_, _, _, _ = print_report(y_test, avg_test_probs, 0.50, name=\"Ensemble MLP (Default)\")\n",
    "\n",
    "print(\"--- Tuned Threshold ---\")\n",
    "cm_best, prec_best, rec_best, f1_best = print_report(y_test, avg_test_probs, avg_threshold, name=\"Ensemble MLP (Tuned)\")"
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
    "    xticks=np.arange(cm_best.shape[1]), yticks=np.arange(cm_best.shape[0]),\n",
    "    xticklabels=['Non-Fraud', 'Fraud'], yticklabels=['Non-Fraud', 'Fraud'],\n",
    "    title=f'Ensemble Confusion Matrix (Threshold = {avg_threshold:.4f})',\n",
    "    ylabel='True Label', xlabel='Predicted Label'\n",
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
    "ax1.plot(fpr, tpr, label=f'ROC (AUC = {roc_auc_score(y_test, avg_test_probs):.4f})', color='steelblue', linewidth=2.5)\n",
    "ax1.plot([0, 1], [0, 1], 'k--', alpha=0.5)\n",
    "ax1.set_xlabel('False Positive Rate', fontsize=12)\n",
    "ax1.set_ylabel('True Positive Rate', fontsize=12)\n",
    "ax1.set_title('ROC Curve (5-Fold Ensemble)', fontsize=13, fontweight='bold')\n",
    "ax1.legend(fontsize=10, loc='lower right')\n",
    "ax1.grid(True, alpha=0.3)\n",
    "\n",
    "ax2.plot(r_curve, p_curve, label=f'PR (AUC = {auc(r_curve, p_curve):.4f})', color='teal', linewidth=2.5)\n",
    "ax2.scatter(rec_best, prec_best, color='crimson', zorder=5, s=80, label=f'Operating Point (F1={f1_best:.4f})')\n",
    "ax2.set_xlabel('Recall', fontsize=12)\n",
    "ax2.set_ylabel('Precision', fontsize=12)\n",
    "ax2.set_title('Precision-Recall Curve (5-Fold Ensemble)', fontsize=13, fontweight='bold')\n",
    "ax2.legend(fontsize=10, loc='lower left')\n",
    "ax2.grid(True, alpha=0.3)\n",
    "plt.tight_layout()\n",
    "plt.show()"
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

with open("keras_mlp_kfold.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1)

print("Notebook keras_mlp_kfold.ipynb with Custom Callback generated successfully!")
