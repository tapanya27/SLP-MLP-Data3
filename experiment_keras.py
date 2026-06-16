import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np
import pandas as pd
import tensorflow as tf
import keras_tuner as kt
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split

# Constants
N_FOLDS = 2
EPOCHS = 10
BATCH_SIZE = 512
PATIENCE = 3
IMBALANCE_RATIO = 0.00172
SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)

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

class F1ThresholdCallback(tf.keras.callbacks.Callback):
    def __init__(self, x_val, y_val, patience=5):
        super(F1ThresholdCallback, self).__init__()
        self.x_val = x_val
        self.y_val = y_val
        self.patience = patience
        self.best_f1 = -1.0
        self.best_threshold = 0.5
        self.best_weights = None
        self.wait = 0
        self.best_epoch = 1
        self.history = []

    def on_epoch_end(self, epoch, logs=None):
        probs = self.model.predict(self.x_val, verbose=0)[:, 1]
        
        best_epoch_f1 = -1.0
        best_epoch_thresh = 0.5
        
        for thresh in np.arange(0.01, 1.00, 0.01):
            preds = (probs >= thresh).astype(int)
            tp = np.sum((self.y_val == 1) & (preds == 1))
            fp = np.sum((self.y_val == 0) & (preds == 1))
            fn = np.sum((self.y_val == 1) & (preds == 0))
            
            p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0
            
            if f1 > best_epoch_f1:
                best_epoch_f1 = f1
                best_epoch_thresh = thresh
                
        self.history.append({
            'epoch': epoch + 1,
            'val_f1': best_epoch_f1,
            'val_threshold': best_epoch_thresh
        })
        
        print(f"  Epoch {epoch+1:02d} | Val F1: {best_epoch_f1:.4f} @ Thresh {best_epoch_thresh:.2f}")
        
        if best_epoch_f1 > self.best_f1:
            self.best_f1 = best_epoch_f1
            self.best_threshold = best_epoch_thresh
            self.best_weights = self.model.get_weights()
            self.best_epoch = epoch + 1
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                print(f"  Early stopping! Best F1: {self.best_f1:.4f} at epoch {self.best_epoch:02d}")
                self.model.stop_training = True

    def on_train_end(self, logs=None):
        if self.best_weights is not None:
            self.model.set_weights(self.best_weights)

def build_hypermodel(hp, input_dim):
    model = tf.keras.Sequential()
    num_layers = hp.Int('num_layers', 1, 3)
    dropout_rate = hp.Float('dropout', 0.1, 0.5, step=0.1)
    
    for i in range(num_layers):
        units = hp.Int(f'units_{i}', 32, 128, step=32)
        if i == 0:
            model.add(tf.keras.layers.Dense(units, input_shape=(input_dim,), kernel_regularizer=tf.keras.regularizers.l2(0.01)))
        else:
            model.add(tf.keras.layers.Dense(units, kernel_regularizer=tf.keras.regularizers.l2(0.01)))
        model.add(tf.keras.layers.LeakyReLU(negative_slope=0.01))
        model.add(tf.keras.layers.Dropout(dropout_rate))
        
    model.add(tf.keras.layers.Dense(2, activation='softmax'))
    
    optimizer_choice = hp.Choice('optimizer', ['adam', 'rmsprop', 'sgd'])
    lr = hp.Float('learning_rate', 1e-4, 1e-2, sampling='log')
    
    if optimizer_choice == 'adam':
        opt = tf.keras.optimizers.Adam(learning_rate=lr)
    elif optimizer_choice == 'rmsprop':
        opt = tf.keras.optimizers.RMSprop(learning_rate=lr)
    else:
        opt = tf.keras.optimizers.SGD(learning_rate=lr, momentum=0.9)
        
    model.compile(optimizer=opt, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

# Load datasets
train_df = pd.read_csv('train_smote.csv')
test_df = pd.read_csv('test_smote.csv')

x_train_full = train_df.drop(columns=['Class']).to_numpy(dtype=np.float64)
y_train_full = train_df['Class'].to_numpy(dtype=np.float64)
x_test = test_df.drop(columns=['Class']).to_numpy(dtype=np.float64)
y_test = test_df['Class'].to_numpy(dtype=np.float64)

# Phase 1: Keras Tuner
print("\n--- PHASE 1: Keras Tuner Search ---")
x_t, x_v, y_t, y_v_raw = train_test_split(x_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=SEED)
ds_idx = downsample_validation(y_v_raw, IMBALANCE_RATIO, seed=SEED)
x_v = x_v[ds_idx]
y_v = y_v_raw[ds_idx]

mean = x_t.mean(axis=0)
std = x_t.std(axis=0)
std[std == 0] = 1.0
x_t_s = (x_t - mean) / std
x_v_s = (x_v - mean) / std

def build_hp_model(hp):
    return build_hypermodel(hp, x_t_s.shape[1])

tuner = kt.RandomSearch(
    build_hp_model,
    objective='val_loss',
    max_trials=10,
    executions_per_trial=1,
    directory='tuner_logs',
    project_name='credit_card_fraud_keras_experiment',
    overwrite=True
)

tuner.search(x_t_s, y_t, epochs=5, validation_data=(x_v_s, y_v), batch_size=BATCH_SIZE, class_weight={0: 1.0, 1: 2.0}, verbose=1)
best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
print("\n=== BEST HYPERPARAMETERS ===")
print(f"Layers: {best_hps.get('num_layers')}")
for i in range(best_hps.get('num_layers')):
    print(f"  Layer {i+1} Units: {best_hps.get(f'units_{i}')}")
print(f"Dropout: {best_hps.get('dropout')}")
print(f"Optimizer: {best_hps.get('optimizer')}")
print(f"LR: {best_hps.get('learning_rate'):.5f}")

print("\n--- PHASE 2: Rigorous K-Fold Evaluation ---")
kf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

for fold, (train_idx, val_idx) in enumerate(kf.split(x_train_full, y_train_full)):
    print(f"\n--- FOLD {fold+1} ---")
    x_tr = x_train_full[train_idx]
    y_tr = y_train_full[train_idx]
    x_val_raw = x_train_full[val_idx]
    y_val_raw = y_train_full[val_idx]
    
    ds_indices = downsample_validation(y_val_raw, IMBALANCE_RATIO, seed=SEED+fold)
    x_val = x_val_raw[ds_indices]
    y_val = y_val_raw[ds_indices]
    
    mean = x_tr.mean(axis=0)
    std = x_tr.std(axis=0)
    std[std == 0] = 1.0
    
    x_tr_s = (x_tr - mean) / std
    x_val_s = (x_val - mean) / std
    x_test_s = (x_test - mean) / std
    
    model = tuner.hypermodel.build(best_hps)
    f1_callback = F1ThresholdCallback(x_val_s, y_val, patience=PATIENCE)
    
    model.fit(
        x_tr_s, y_tr,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        verbose=0,
        class_weight={0: 1.0, 1: 2.0},
        callbacks=[f1_callback]
    )

    test_probs = model.predict(x_test_s, verbose=0)[:, 1]
    preds = (test_probs >= f1_callback.best_threshold).astype(int)
    cm = confusion_matrix(y_test, preds)
    tp = cm[1, 1]; fp = cm[0, 1]; fn = cm[1, 0]
    p = tp / (tp + fp) if tp+fp > 0 else 0
    r = tp / (tp + fn) if tp+fn > 0 else 0
    f1 = 2*p*r/(p+r) if p+r > 0 else 0
    print(f"Fold {fold+1} Test F1: {f1:.4f} (TP={tp}, FP={fp}, FN={fn})")

print("\nDone!")
