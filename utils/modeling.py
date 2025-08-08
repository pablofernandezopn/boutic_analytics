# Advanced Classification Methods for Vector/Embedding Data
import numpy as np
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              ExtraTreesClassifier, VotingClassifier)
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
import xgboost as xgb
import lightgbm as lgb
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import warnings
from  sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings('ignore')


def compare_classification_methods(X_train, X_test, y_train, y_test, cv_folds=5):
    """
    Compare multiple classification methods and return performance metrics
    """

    # === antes de definir models ===

    pos = (y_train == 1).sum()
    neg = (y_train == 0).sum()
    scale_pos = neg / max(pos, 1)  # p/ XGBoost
    cw_bal = "balanced"  # p/ estimadores sklearn

    # opcional: pesos explícitos para MLP vía sample_weight (ver fit más abajo)
    classes = np.array([0, 1])
    class_weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    w_map = {c: w for c, w in zip(classes, class_weights)}
    sample_weight_train = y_train.map(w_map).values

    # Define models to compare
    models = {
        # 1) Árboles / Boosting
        'XGBoost': xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.07,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=scale_pos,  # << clave
            eval_metric='aucpr',  # métrica para desbalanceo
            random_state=42
        ),
        'LightGBM': lgb.LGBMClassifier(
            n_estimators=300, max_depth=-1, num_leaves=63,
            learning_rate=0.07, subsample=0.8, colsample_bytree=0.8,
            class_weight='balanced',  # o is_unbalance=True (no ambos)
            random_state=42, verbose=-1
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=400, max_depth=None,
            min_samples_leaf=2,  # suaviza y sube recall
            class_weight='balanced_subsample',  # mejor que 'balanced' en RF
            random_state=42
        ),
        'Extra Trees': ExtraTreesClassifier(
            n_estimators=400, max_depth=None,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=42
        ),

        # 2) SVM (probabilidades calibradas ayudan en PR AUC)
        'SVM (RBF)': Pipeline([
            ('scaler', StandardScaler()),
            ('svm', SVC(kernel='rbf', C=1.0, gamma='scale',
                        class_weight=cw_bal, probability=True, random_state=42))
        ]),
        'SVM (Linear)': Pipeline([
            ('scaler', StandardScaler()),
            ('svm', SVC(kernel='linear', C=1.0,
                        class_weight=cw_bal, probability=True, random_state=42))
        ]),

        # 3) Lineal
        'Logistic Regression': Pipeline([
            ('scaler', StandardScaler()),
            ('lr', LogisticRegression(
                C=1.0, max_iter=2000, class_weight=cw_bal, random_state=42))
        ]),

        # 4) KNN (no tiene class_weight -> considera oversampling en train)
        'K-Nearest Neighbors': Pipeline([
            ('scaler', StandardScaler()),
            ('knn', KNeighborsClassifier(n_neighbors=7, weights='distance', metric='cosine'))
        ]),

        # 5) MLP (sin class_weight nativo -> pásale sample_weight al fit)
        'MLP (Optimized)': Pipeline([
            ('scaler', StandardScaler()),
            ('mlp', MLPClassifier(hidden_layer_sizes=(200, 100, 50),
                                  activation='relu', solver='adam',
                                  alpha=1e-3, learning_rate_init=1e-3,
                                  max_iter=600, early_stopping=True,
                                  validation_fraction=0.1, n_iter_no_change=20,
                                  random_state=42))
        ])
    }

    results = {}

    print("Training and evaluating models...")
    print("=" * 60)

    for name, model in models.items():
        print(f"\nTraining {name}...")

        try:
            # Cross-validation scores
            cv_scores = cross_val_score(model, X_train, y_train,
                                        cv=cv_folds, scoring='f1_weighted')

            # Fit and predict
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            # Calculate test accuracy
            test_accuracy = (y_pred == y_test).mean()

            results[name] = {
                'model': model,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'test_accuracy': test_accuracy,
                'predictions': y_pred,

            }

            print(f"  CV F1-Score: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
            print(f"  Test Accuracy: {test_accuracy:.4f}")

        except Exception as e:
            print(f"  Error training {name}: {str(e)}")
            continue

    return [models.keys(), results]


def create_ensemble_models(X_train, X_test, y_train, y_test):
    """
    Create ensemble models that often perform better than individual classifiers
    """

    # Best individual models for ensemble
    base_models = [
        ('xgb', xgb.XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')),
        ('lgb', lgb.LGBMClassifier(n_estimators=100, random_state=42, verbose=-1)),
        ('rf', RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')),
        ('svm', Pipeline([
            ('scaler', StandardScaler()),
            ('svm', SVC(probability=True, random_state=42, class_weight='balanced'))
        ]))
    ]

    # Voting classifier (ensemble)
    ensemble_hard = VotingClassifier(
        estimators=base_models,
        voting='hard'
    )

    ensemble_soft = VotingClassifier(
        estimators=base_models,
        voting='soft'
    )

    print("\nTraining Ensemble Models...")
    print("=" * 40)

    ensemble_results = {}

    for name, ensemble in [('Hard Voting', ensemble_hard), ('Soft Voting', ensemble_soft)]:
        print(f"\nTraining {name} Ensemble...")

        ensemble.fit(X_train, y_train)
        y_pred = ensemble.predict(X_test)
        accuracy = (y_pred == y_test).mean()

        ensemble_results[name] = {
            'model': ensemble,
            'test_accuracy': accuracy,
            'predictions': y_pred
        }

        print(f"  Test Accuracy: {accuracy:.4f}")

    return ensemble_results


def get_model_recommendations(results):
    """
    Analyze results and provide recommendations
    """
    print("\n" + "=" * 60)
    print("MODEL PERFORMANCE RANKING")
    print("=" * 60)

    # Sort by test accuracy
    sorted_results = sorted(results.items(),
                            key=lambda x: x[1]['test_accuracy'],
                            reverse=True)

    print("Rank | Model                 | Test Accuracy | CV F1-Score")
    print("-" * 60)

    for i, (name, metrics) in enumerate(sorted_results, 1):
        cv_score = metrics.get('cv_mean', 0)
        test_acc = metrics['test_accuracy']
        print(f"{i:4d} | {name:20s} | {test_acc:11.4f} | {cv_score:9.4f}")

    # Recommendations
    best_model = sorted_results[0]
    print(f"\n🏆 BEST MODEL: {best_model[0]}")
    print(f"   Test Accuracy: {best_model[1]['test_accuracy']:.4f}")

    print("\n📊 RECOMMENDATIONS:")

    # Tree-based models
    tree_models = [name for name, _ in sorted_results
                   if any(tree in name.lower() for tree in ['xgb', 'lightgbm', 'random', 'extra'])]
    if tree_models:
        print(f"   • Tree-based models performing well: {', '.join(tree_models[:2])}")

    # SVM performance
    svm_models = [name for name, _ in sorted_results if 'svm' in name.lower()]
    if svm_models:
        svm_rank = [i for i, (name, _) in enumerate(sorted_results, 1) if name in svm_models][0]
        if svm_rank <= 3:
            print(f"   • SVM is competitive (rank {svm_rank}) - good for high-dimensional data")

    # General advice
    print(f"   • For embedding/vector data, try: XGBoost, LightGBM, or SVM first")
    print(f"   • Consider ensemble methods for final model")
    print(f"   • Use the top 2-3 models in a voting ensemble")

    return sorted_results


# Example usage function
def run_comprehensive_comparison(X_train, X_test, y_train, y_test):
    """
    Run complete model comparison pipeline
    """
    print("🚀 COMPREHENSIVE MODEL COMPARISON")
    print("=" * 60)
    print(f"Training set size: {X_train.shape}")
    print(f"Test set size: {X_test.shape}")
    print(f"Number of features: {X_train.shape[1]}")
    print(f"Number of classes: {len(np.unique(y_train))}")

    # Compare individual models
    individual_results = compare_classification_methods(X_train, X_test, y_train, y_test)

    # Create and test ensemble models
    ensemble_results = create_ensemble_models(X_train, X_test, y_train, y_test)

    # Combine results
    all_results = {**individual_results, **ensemble_results}

    # Get recommendations
    recommendations = get_model_recommendations(all_results)

    return all_results, recommendations


# Quick implementation example
"""
# Run this after you have your train/test split ready:

results, recommendations = run_comprehensive_comparison(X_train, X_test, y_train, y_test)

# Get the best model
best_model_name = recommendations[0][0]
best_model = results[best_model_name]['model']

# Use for final predictions
final_predictions = best_model.predict(X_test)

# Evaluate with the comprehensive evaluation function
metrics = quick_evaluate(best_model, X_test, y_test, 
                        model_name=best_model_name)
"""



# ---- PLOTTING UTILITIES (append to end of file) ----
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc, precision_recall_curve
)
from sklearn.preprocessing import label_binarize
import numpy as np

def _get_proba_or_score(model, X):
    # Works with pipelines or raw estimators
    try:
        return model.predict_proba(X), "proba"
    except Exception:
        try:
            s = model.decision_function(X)
            # convert to "probability-like" via min-max for PR plotting
            s2 = (s - np.min(s)) / (np.max(s) - np.min(s) + 1e-9)
            return s2, "score"
        except Exception:
            # fallback to hard predictions (no ROC/PR possible)
            return None, "none"

def plot_model_bars(results):
    names = list(results.keys())
    test_acc = [results[n]['test_accuracy'] for n in names]
    cv_mean  = [results[n].get('cv_mean', np.nan) for n in names]
    cv_std   = [results[n].get('cv_std', 0.0) for n in names]

    x = np.arange(len(names))

    plt.figure()
    plt.bar(x, test_acc)
    plt.xticks(x, names, rotation=45, ha='right')
    plt.ylabel("Test Accuracy")
    plt.title("Model Test Accuracy")
    plt.tight_layout()
    plt.show()

    plt.figure()
    plt.bar(x, cv_mean, yerr=cv_std)
    plt.xticks(x, names, rotation=45, ha='right')
    plt.ylabel("CV F1-Score (mean ± std)")
    plt.title("Cross-Validation Performance")
    plt.tight_layout()
    plt.show()

def plot_confusion(best_model, X_test, y_test, model_name="Best Model"):
    y_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure()
    disp = ConfusionMatrixDisplay(cm)
    disp.plot(values_format='d')
    plt.title(f"Confusion Matrix – {model_name}")
    plt.tight_layout()
    plt.show()

def plot_roc(best_model, X_test, y_test, classes=None, model_name="Best Model"):
    proba, mode = _get_proba_or_score(best_model, X_test)
    if mode == "none":
        print("ROC: model lacks predict_proba/decision_function.")
        return

    y = y_test
    if classes is None:
        classes = np.unique(y)
    n_classes = len(classes)

    # Binarize for multiclass
    y_bin = label_binarize(y, classes=classes) if n_classes > 2 else y
    plt.figure()

    if n_classes == 2:
        # proba/score for the positive class
        if isinstance(proba, tuple) or (hasattr(proba, "shape") and proba.ndim == 2):
            s = proba[:, 1] if hasattr(proba, "shape") and proba.ndim == 2 else proba[0][:, 1]
        else:
            s = proba
        fpr, tpr, _ = roc_curve(y, s)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    else:
        # One-vs-rest ROC
        if isinstance(proba, np.ndarray) and proba.ndim == 1:
            print("ROC: need class-wise scores for multiclass.")
            return
        if isinstance(proba, tuple):
            proba = proba[0]
        for i, cls in enumerate(classes):
            fpr, tpr, _ = roc_curve(y_bin[:, i], proba[:, i])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f"{cls} (AUC={roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve – {model_name}")
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_pr(best_model, X_test, y_test, classes=None, model_name="Best Model"):
    proba, mode = _get_proba_or_score(best_model, X_test)
    if mode == "none":
        print("PR: model lacks predict_proba/decision_function.")
        return

    y = y_test
    if classes is None:
        classes = np.unique(y)
    n_classes = len(classes)

    # Binarize for multiclass
    y_bin = label_binarize(y, classes=classes) if n_classes > 2 else y
    plt.figure()

    if n_classes == 2:
        if isinstance(proba, tuple) or (hasattr(proba, "shape") and proba.ndim == 2):
            s = proba[:, 1] if hasattr(proba, "shape") and proba.ndim == 2 else proba[0][:, 1]
        else:
            s = proba
        prec, rec, _ = precision_recall_curve(y, s)
        plt.plot(rec, prec, label="PR Curve")
    else:
        if isinstance(proba, np.ndarray) and proba.ndim == 1:
            print("PR: need class-wise scores for multiclass.")
            return
        if isinstance(proba, tuple):
            proba = proba[0]
        for i, cls in enumerate(classes):
            prec, rec, _ = precision_recall_curve(y_bin[:, i], proba[:, i])
            plt.plot(rec, prec, label=str(cls))

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision–Recall Curve – {model_name}")
    plt.legend()
    plt.tight_layout()
    plt.show()

# ---- EXAMPLE: call after running run_comprehensive_comparison(...) ----
# results, recommendations = run_comprehensive_comparison(X_train, X_test, y_train, y_test)
# plot_model_bars(results)
# best_name = recommendations[0][0]
# best_model = results[best_name]['model']
# plot_confusion(best_model, X_test, y_test, model_name=best_name)
# plot_roc(best_model, X_test, y_test, model_name=best_name)
# plot_pr(best_model, X_test, y_test, model_name=best_name)
