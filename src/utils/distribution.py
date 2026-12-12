import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def plot_descriptor_distribution(df, descriptor, label_col="label"):
    plt.figure(figsize=(8, 5))

    sns.boxplot(
        data=df,
        x=label_col,
        y=descriptor,
        showfliers=False
    )

    sns.stripplot(
        data=df,
        x=label_col,
        y=descriptor,
        hue=label_col,
        jitter=True,
        alpha=0.5
    )

    plt.title(f"Distribución de {descriptor}")
    plt.xlabel("Clase")
    plt.ylabel(descriptor)

    plt.legend([], [], frameon=False)
    plt.tight_layout()
    plt.show()

features_df = pd.read_csv("data/features_dataset.csv")

# plot_descriptor_distribution(features_df, "knee_angle_symmetry")
# plot_descriptor_distribution(features_df, "inactive_ratio")
# plot_descriptor_distribution(features_df, "mean_active_limbs")
# plot_descriptor_distribution(features_df, "max_rotation")
# plot_descriptor_distribution(features_df, "entropy")
# plot_descriptor_distribution(features_df, "max_lift")
plot_descriptor_distribution(features_df, "movement_range")