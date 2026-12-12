import matplotlib.pyplot as plt
from matplotlib_venn import venn2

# Figura
fig, ax = plt.subplots(figsize=(6.4, 4.2))

# Diagrama de Venn
v = venn2(
    subsets=(8, 8, 90),  # (solo clínico, solo pose, intersección)
    set_labels=('Dataset clínico', 'Dataset de pose'),
    ax=ax
)

# Colores suaves tipo paper
colors = {
    '10': '#7EA6E0',  # azul suave
    '01': '#8BCB9B',  # verde suave
    '11': '#B7A6E6'   # morado suave
}

for pid, color in colors.items():
    patch = v.get_patch_by_id(pid)
    if patch:
        patch.set_color(color)
        patch.set_alpha(0.75)
        patch.set_edgecolor('none')  # sin borde negro
        patch.set_linewidth(0)

# Etiquetas de conjuntos
for text in v.set_labels:
    if text:
        text.set_fontsize(11)
        text.set_fontweight('semibold')

# Números: todos del mismo tamaño
for text in v.subset_labels:
    if text:
        text.set_fontsize(13)
        text.set_fontweight('semibold')

# Hacer el 90 un poco más discreto
v.get_label_by_id('11').set_fontsize(12)

# Título sobrio
ax.set_title('Correspondencia de pacientes entre modalidades',
             fontsize=13, pad=10)

# Limpiar ejes
ax.set_axis_off()

# Guardar
plt.tight_layout()
plt.savefig('venn_datasets.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.show()