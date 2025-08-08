import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score
)
from sklearn.preprocessing import label_binarize
import warnings

warnings.filterwarnings('ignore')


def evaluate_classification(y_true, y_pred, y_pred_proba=None, class_names=None,
                            model_name="Model", plot_figures=True, figsize=(15, 10)):
    """
    Comprehensive evaluation of classification model performance

    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    y_pred_proba : array-like, optional
        Predicted probabilities (for ROC/PR curves)
    class_names : list, optional
        Names of classes for better visualization
    model_name : str
        Name of the model for titles
    plot_figures : bool
        Whether to generate plots
    figsize : tuple
        Figure size for plots

    Returns:
    --------
    dict : Dictionary containing all evaluation metrics
    """

    # Basic metrics
    accuracy = accuracy_score(y_true, y_pred)

    # Determine if binary or multiclass
    unique_classes = np.unique(y_true)
    n_classes = len(unique_classes)
    is_binary = n_classes == 2

    # Calculate metrics based on problem type
    if is_binary:
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)

        # AUC-ROC for binary classification
        if y_pred_proba is not None:
            if y_pred_proba.ndim > 1 and y_pred_proba.shape[1] > 1:
                # Take probability of positive class
                y_proba_pos = y_pred_proba[:, 1]
            else:
                y_proba_pos = y_pred_proba.ravel()
            auc_roc = roc_auc_score(y_true, y_proba_pos)
            avg_precision = average_precision_score(y_true, y_proba_pos)
        else:
            auc_roc = None
            avg_precision = None
    else:
        # Multiclass metrics
        precision = precision_score(y_true, y_pred, average='weighted')
        recall = recall_score(y_true, y_pred, average='weighted')
        f1 = f1_score(y_true, y_pred, average='weighted')

        # Multiclass AUC (one-vs-rest)
        if y_pred_proba is not None:
            y_true_bin = label_binarize(y_true, classes=unique_classes)
            if n_classes == 2:
                y_true_bin = np.column_stack([1 - y_true_bin, y_true_bin])
            auc_roc = roc_auc_score(y_true_bin, y_pred_proba,
                                    average='weighted', multi_class='ovr')
            avg_precision = average_precision_score(y_true_bin, y_pred_proba,
                                                    average='weighted')
        else:
            auc_roc = None
            avg_precision = None

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)

    # Classification Report
    if class_names is None:
        class_names = [f"Class {i}" for i in unique_classes]

    class_report = classification_report(y_true, y_pred,
                                         target_names=class_names,
                                         output_dict=True)

    # Store all metrics
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'auc_roc': auc_roc,
        'avg_precision': avg_precision,
        'confusion_matrix': cm,
        'classification_report': class_report,
        'n_classes': n_classes,
        'is_binary': is_binary
    }

    # Print summary
    print(f"=== {model_name} Classification Evaluation ===")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    if auc_roc is not None:
        print(f"AUC-ROC: {auc_roc:.4f}")
        print(f"Average Precision: {avg_precision:.4f}")
    print("\n" + "=" * 50 + "\n")

    # Detailed classification report
    print("Classification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))

    # Generate plots
    if plot_figures:
        if is_binary and y_pred_proba is not None:
            fig, axes = plt.subplots(2, 2, figsize=figsize)
            fig.suptitle(f'{model_name} - Performance Evaluation', fontsize=16)

            # Confusion Matrix
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                        xticklabels=class_names, yticklabels=class_names,
                        ax=axes[0, 0])
            axes[0, 0].set_title('Confusion Matrix')
            axes[0, 0].set_ylabel('True Label')
            axes[0, 0].set_xlabel('Predicted Label')

            # ROC Curve
            if y_pred_proba.ndim > 1:
                y_proba_pos = y_pred_proba[:, 1]
            else:
                y_proba_pos = y_pred_proba.ravel()
            fpr, tpr, _ = roc_curve(y_true, y_proba_pos)
            axes[0, 1].plot(fpr, tpr, linewidth=2,
                            label=f'ROC Curve (AUC = {auc_roc:.3f})')
            axes[0, 1].plot([0, 1], [0, 1], 'k--', alpha=0.5)
            axes[0, 1].set_xlabel('False Positive Rate')
            axes[0, 1].set_ylabel('True Positive Rate')
            axes[0, 1].set_title('ROC Curve')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)

            # Precision-Recall Curve
            precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_proba_pos)
            axes[1, 0].plot(recall_curve, precision_curve, linewidth=2,
                            label=f'PR Curve (AP = {avg_precision:.3f})')
            axes[1, 0].set_xlabel('Recall')
            axes[1, 0].set_ylabel('Precision')
            axes[1, 0].set_title('Precision-Recall Curve')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)

            # Feature importance or metrics bar plot
            metrics_data = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
            metrics_values = [accuracy, precision, recall, f1, auc_roc]
            bars = axes[1, 1].bar(metrics_data, metrics_values,
                                  color=['skyblue', 'lightgreen', 'orange', 'pink', 'lightcoral'])
            axes[1, 1].set_title('Performance Metrics')
            axes[1, 1].set_ylabel('Score')
            axes[1, 1].set_ylim(0, 1)

            # Add value labels on bars
            for bar, value in zip(bars, metrics_values):
                axes[1, 1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                                f'{value:.3f}', ha='center', va='bottom')

            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.show()

        else:
            # For multiclass or when no probabilities available
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            fig.suptitle(f'{model_name} - Performance Evaluation', fontsize=16)

            # Confusion Matrix
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                        xticklabels=class_names, yticklabels=class_names,
                        ax=axes[0])
            axes[0].set_title('Confusion Matrix')
            axes[0].set_ylabel('True Label')
            axes[0].set_xlabel('Predicted Label')

            # Metrics bar plot
            metrics_data = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
            metrics_values = [accuracy, precision, recall, f1]
            if auc_roc is not None:
                metrics_data.append('AUC-ROC')
                metrics_values.append(auc_roc)

            bars = axes[1].bar(metrics_data, metrics_values,
                               color=['skyblue', 'lightgreen', 'orange', 'pink', 'lightcoral'])
            axes[1].set_title('Performance Metrics')
            axes[1].set_ylabel('Score')
            axes[1].set_ylim(0, 1)

            # Add value labels on bars
            for bar, value in zip(bars, metrics_values):
                axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                             f'{value:.3f}', ha='center', va='bottom')

            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.show()

    return metrics


# Example usage:
def quick_evaluate(model, X_test, y_test, class_names=None, model_name="Model"):
    """
    Quick evaluation wrapper for fitted sklearn models
    """
    y_pred = model.predict(X_test)

    # Try to get prediction probabilities
    try:
        y_pred_proba = model.predict_proba(X_test)
    except:
        y_pred_proba = None

    return evaluate_classification(y_test, y_pred, y_pred_proba,
                                   class_names=class_names, model_name=model_name)


# Example usage with your data:
"""
# After training your model:
from sklearn.ensemble import RandomForestClassifier

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Evaluate
metrics = quick_evaluate(model, X_test, y_test, 
                        class_names=['Class 0', 'Class 1'], 
                        model_name="Random Forest")

# Or manual evaluation:
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)
metrics = evaluate_classification(y_test, y_pred, y_pred_proba, 
                                class_names=['Class 0', 'Class 1'],
                                model_name="Random Forest")
"""