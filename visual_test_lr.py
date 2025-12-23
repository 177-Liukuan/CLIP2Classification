import matplotlib.pyplot as plt

# 数据
ls_values = [0.0, 0.05, 0.1, 0.2, 0.3]
peak_accs = [96.28, 96.69, 96.71, 96.58, 96.66]
final_accs = [96.12, 96.52, 96.52, 96.52, 96.42]

plt.figure(figsize=(10, 6))

# 绘制曲线
plt.plot(ls_values, peak_accs, marker='^', linestyle='-',
         linewidth=2, color='#8E44AD', label='Peak Val Accuracy')
plt.plot(ls_values, final_accs, marker='o', linestyle='--',
         linewidth=2, color='#2ECC71', label='Final Val Accuracy')

# 标注关键点
plt.annotate('No Smoothing (-0.4%)', xy=(0.0, 96.12), xytext=(0.02, 96.05),
             arrowprops=dict(facecolor='red', shrink=0.05), fontsize=10, color='red')

plt.annotate('Optimal (0.1)', xy=(0.1, 96.71), xytext=(0.1, 96.75),
             arrowprops=dict(facecolor='black', shrink=0.05), fontsize=10, ha='center')

plt.title('Impact of Label Smoothing on Model Performance', fontsize=14)
plt.xlabel('Label Smoothing Factor (ε)', fontsize=12)
plt.ylabel('Accuracy (%)', fontsize=12)
plt.grid(True, alpha=0.3)
plt.legend()
plt.ylim(96.0, 96.8)  # 缩放Y轴以突显差异

# 保存
plt.savefig('result_flowers/ls_ablation.png', dpi=300)
plt.show()
