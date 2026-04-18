import shap
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend - needed for server
import matplotlib.pyplot as plt
import numpy as np
import os

FEATURE_NAMES = [
    "Stress Level", "Sleep Quality", "Anxiety Level", "Mood Fluctuations",
    "Social Isolation", "Low Energy", "Appetite Change",
    "Focus Issues", "Overwhelmed", "Physical Symptoms"
]

def generate_shap_plot(model, feature_array, output_path="static/shap_plot.png"):
    """
    Generates a SHAP horizontal bar chart for the RandomForest model.
    feature_array: 2D numpy array (1, 10) of RAW (unscaled) values.
    """
    try:
        feature_vals = np.array(feature_array).flatten()

        # TreeExplainer works directly on the RF model (no scaler needed, we pass raw)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(feature_array)  # list of arrays, one per class

        # model.classes_ = ['high', 'low risk', 'medium']
        # Pick index for 'high' class contributions
        class_list = list(model.classes_)
        high_idx = class_list.index('high') if 'high' in class_list else 0
        sv = np.array(shap_values[high_idx]).flatten()  # shape (10,)

        # Sort by absolute impact
        sort_idx = np.argsort(np.abs(sv))
        sorted_sv = sv[sort_idx]
        sorted_names = [f"{FEATURE_NAMES[i]}" for i in sort_idx]
        sorted_vals  = [f"(ans: {int(feature_vals[i])})" for i in sort_idx]
        bar_labels   = [f"{n} {v}" for n, v in zip(sorted_names, sorted_vals)]
        colors = ['#ef4444' if v > 0 else '#10b981' for v in sorted_sv]

        fig, ax = plt.subplots(figsize=(8, 4.5))
        fig.patch.set_facecolor('#f8fafc')
        ax.set_facecolor('#f8fafc')

        bars = ax.barh(bar_labels, sorted_sv, color=colors, edgecolor='none', height=0.6)
        ax.axvline(0, color='#94a3b8', linewidth=1)
        ax.set_xlabel('SHAP Value  (Red → raises risk  |  Green → lowers risk)', fontsize=9, color='#64748b')
        ax.set_title('Explainable AI: Feature Contributions to Your Risk Score', fontsize=11, fontweight='bold', color='#1f2937', pad=12)

        for bar, val in zip(bars, sorted_sv):
            ax.text(bar.get_width() + (0.002 if val >= 0 else -0.002),
                    bar.get_y() + bar.get_height() / 2,
                    f'{val:+.3f}', va='center', ha='left' if val >= 0 else 'right',
                    fontsize=8, color='#374151')

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(axis='y', labelsize=8.5, colors='#374151')
        ax.tick_params(axis='x', labelsize=8, colors='#94a3b8')

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        return True

    except Exception as e:
        print(f"[XAI Error] {e}")
        import traceback; traceback.print_exc()
        return False
