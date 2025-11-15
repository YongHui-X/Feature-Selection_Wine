import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

'''
Main Program
'''
df = pd.read_csv('wine.csv')
print(df.head(), '\n')

corr_mat = df.corr() 

print(corr_mat, '\n')
sns.set_style('darkgrid')
sns.pairplot(df, hue='Cultivar', height=1.5, aspect=1.0, palette='tab10')

plt.figure(figsize=(16,12))
sns.heatmap(data=corr_mat, annot=True, cmap='GnBu')
plt.show(block=True)

'''Feature Selection'''
print('Starting Feature Selection...')

label = 'Cultivar'
#filtering for features that have a strong relationship (positive or negative) with target label Cultivar
cond = ((corr_mat[label] < -0.5) | (corr_mat[label] > 0.5))

#It selects: Only the strong features for the rows and for the columns
candidates_df = corr_mat.loc[cond , cond] #row, col

candidates_df = candidates_df.drop(index=[label], columns=[label]) #remove label from first col
candidates_df[label] = corr_mat.loc[candidates_df.index, label] #append label to last col

print(candidates_df, '\n')

#used to store the best features
accept = []

#iteratively compares features against peers and label
'''
1. Find group of correlated features
2. Keep the best one
3. Remove the redundant ones
4. Rerun the comparison on the reduced set 
'''

while len(candidates_df.columns) > 1: #stop when left with only label
    #inspect each feature in turn
    feature = candidates_df.columns[0]

    #get all peers of these features, except label
    peers = candidates_df[feature].drop(labels=[label], errors='ignore')
    print("peers of ", feature, '=\n', peers, '\n', sep='')

    #look for other features that are highly -correlated with current feature. only consider postively correlated to remove redundancy
    high_corr = peers[peers > 0.6] #using threshold of 0.6 to filter
    print('high corr =\n', high_corr, '\n', sep='')

    #extract the pearson correlation values of each of these
    alike = candidates_df.loc[high_corr.index, label]
    print('correlation w.r.t label =\n', alike, '\n', sep='')

    #idxmax to get features most correlated with our label
    #abs gets max values, regardless negative or postive values, conver to postive. idxmas gets highest value
    top = alike.abs().idxmax() #row-label(feature-name) of max-value
    accept.append(top)

    #place index-names into array, to use them for parameters in drop function
    alike = list(alike.index)

    #remove feature from candidates_df since we done. results in smaller candidates each time.
    candidates_df = candidates_df.drop(columns=alike, index=alike)

    #check after dropping features
    print(candidates_df, '\n')

#features selected
print('Selected features = ', accept)