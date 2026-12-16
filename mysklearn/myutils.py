# TODO: your reusable general-purpose functions here
# all general purpose functions for decision tree
import numpy as np


def get_attribute_dom(X, header):

    domains = {}
    for i, att in enumerate(header):
        domains[att] = sorted(set(row[i] for row in X ))
    return domains

def majority_vote(labels):
    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    max_count = max(counts.values())
    return sorted(label for label in counts if counts[label] == max_count)[0]

def entropy(labels):
    n = len(labels)
    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return -sum((c / n) * np.log2(c / n) for c in counts.values())

def partition_inst(instances, attribute, header, attribute_domains):
    att_index = header.index(attribute)
    partitions = {}
    for value in attribute_domains[attribute]:
        partitions[value] = [row for row in instances if row[att_index] == value]
    return partitions

def select_attribute(instances, attributes, header, attribute_domains):
    best_attribute = None
    best_e_new = None
    n = len(instances)
    for attribute in attributes:
        partitions = partition_inst(instances, attribute, header, attribute_domains)
        e_new = 0.0
        for partition in partitions.values():
            if len(partition) > 0:
                e_new += (len(partition) / n ) * entropy([row[-1] for row in partition])
        if best_e_new is None or e_new < best_e_new  - 1e-12:
            best_e_new = e_new
            best_attribute = attribute
    return best_attribute

def same_class(instances):
    first_label = instances[0][-1]
    return all(row[-1] == first_label for row in instances)

def tdidt(current_instances, available_attributes, header, attribute_domains, parent_size, F=None):
    if F is not None and F < len(available_attributes): #check
        candidates = available_attributes.copy()
        np.random.shuffle(candidates)
        candidates = candidates[:F]
    else:
        candidates = available_attributes
    split_attribute = select_attribute(current_instances, candidates, header, attribute_domains)
    available_attributes = available_attributes.copy()
    available_attributes.remove(split_attribute)
    tree = ["Attribute", split_attribute]

    partitions = partition_inst(current_instances, split_attribute, header, attribute_domains)

    for att_value, att_partition in partitions.items():
        value_subtree = ["Value", att_value]

        if len(att_partition) > 0 and same_class(att_partition):
            leaf = ["Leaf", att_partition[0][-1], len(att_partition), len(current_instances)]
            value_subtree.append(leaf)
        elif len(att_partition) > 0 and len(available_attributes) == 0:
            label = majority_vote([row[-1] for row in att_partition])
            leaf = ["Leaf", label, len(att_partition), len(current_instances)]
            value_subtree.append(leaf)
        elif len(att_partition) == 0:
            label = majority_vote([row[-1] for row in current_instances])
            return ["Leaf", label, len(current_instances), parent_size]
        else: 
            subtree = tdidt(att_partition, available_attributes, header, attribute_domains, len(current_instances), F)
            value_subtree.append(subtree)
        tree.append(value_subtree)
    return tree

def tdidt_predict(tree, instance, header):
    if tree[0] == "Leaf":
        return tree[1]
    att_index = header.index(tree[1])
    for value_subtree in tree[2:]:
        if value_subtree[1] == instance[att_index]:
            return tdidt_predict(value_subtree[2], instance, header)
    return None
    
def collect_rules(tree, conditions, rules):
    if tree[0] == "Leaf":
        rules.append((conditions, tree[1]))
        return 
    attribute = tree[1]
    for value_subtree in tree[2:]: 
        collect_rules(value_subtree[2], conditions + [(attribute, value_subtree[1])], rules)