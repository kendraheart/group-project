##############################################
# Programmer: Kay Chavez
# Class: Cpsc 322-01, Fall 2026
# Programming Assignment #3
# 10/16/2026
##############################################
import matplotlib.pyplot as plt
from mysklearn.mypytable import MyPyTable


def frequency_diagram(table: MyPyTable, attribute_name):
    values = table.get_column(attribute_name, include_missing_values = False)

    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1

    labels = counts.keys()
    frequencies = [counts[label] for label in labels]

    plt.figure(figsize=(13, 5))
    plt.bar(labels, frequencies)
    plt.title("Frequency Diagram: " + attribute_name)
    plt.xlabel(attribute_name)
    plt.ylabel("Frequency")
    plt.show()


def histogram(values, title, xlabel, ylabel):
    plt.hist(values, bins = 10, edgecolor="black")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.show()


def box_plot_category(table, category_attr, value_attr, title, xlabel, ylabel):
    categories = table.get_column(category_attr, include_missing_values=False)
    values = table.get_column(value_attr, include_missing_values=False)

    group_by = {}
    for category, value in zip(categories, values):
        group_by.setdefault(category, []).append(value)

    keys = group_by.keys()
    groups = [group_by[i] for i in keys]
    labels = [str(i) for i in keys]


    plt.figure(figsize=(13, 5))
    plt.boxplot(groups, labels = labels)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.show()
 



    


        
    




