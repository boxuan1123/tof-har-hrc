import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import pandas as pd
import sys



########################################################################################################################################################################
### Confusion Matrix
########################################################################################################################################################################

def draw_confusion_matrix(y_true, predicted_labels):

    # Determine the category label
    true_labels = np.unique(np.concatenate((y_true, predicted_labels)))

    # Calculate the confusion matrix
    cm = confusion_matrix(y_true, predicted_labels, labels=true_labels)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]  # 归一化

    # Setting up the drawing
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.size'] = 28

    plt.figure(figsize=(15, 12)) 
    heatmap = sns.heatmap(cm_normalized, annot=True, fmt=".2%", cmap='plasma', xticklabels=true_labels, yticklabels=true_labels)
    plt.title('Normalized Confusion Matrix')
    plt.xlabel('Prediction Label')
    plt.ylabel('Ground Truth Label')

    # Add a color bar
    colorbar = plt.colorbar(heatmap.collections[0], ax=heatmap)
    colorbar.set_label('Percentage')

    plt.xticks(rotation=45)
    plt.yticks(rotation=45)

    # Display Graphics
    plt.tight_layout()
    plt.show()





########################################################################################################################################################################
### Test and Plot
########################################################################################################################################################################

file_path = "Data_HarTest/sampling_Boxuan_03/CoMa.xlsx"

df = pd.read_excel(file_path)
data_array = df.to_numpy()
print(np.shape(data_array))

y_true = data_array[:,0]
predicted_labels = data_array[:,3]
draw_confusion_matrix(y_true, predicted_labels)



