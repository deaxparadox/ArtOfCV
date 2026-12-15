# 3.2 Classical ML Applied to Images

Part of [Chapter 3, Machine Learning Foundations for Vision](README.md#chapter-3-machine-learning-foundations-for-vision). It uses the split and evaluation decisions from [3.1 Core Machine Learning Concepts](QA-3.1-core-ml-concepts.md).

The dock has inspected label crops and wants to turn them into a usable damage classifier. The lessons follow that work from raw-pixel similarity to a vocabulary of local patterns. Each experiment controls a different failure, so its results answer a particular question about the representation or classifier.

## Study units

- [3.2.1 k-Nearest Neighbors on Raw Pixels and Features](QA-3.2.1-k-nearest-neighbors.md)
- [3.2.2 Support Vector Machines and the Kernel Trick](QA-3.2.2-support-vector-machines.md)
- [3.2.3 Decision Trees and Random Forests](QA-3.2.3-decision-trees-and-random-forests.md)
- [3.2.4 Bag of Visual Words](QA-3.2.4-bag-of-visual-words.md)

## Running the examples

Run the commands below from `docs/cv`. The first lesson needs only NumPy. The remaining examples also use scikit-learn. They generate their own input data.

```bash
python -m venv .venv
.venv/bin/python -m pip install numpy==2.3.5 scikit-learn==1.7.2
.venv/bin/python code/image_knn.py
.venv/bin/python code/image_svm.py
.venv/bin/python code/label_trees.py
.venv/bin/python code/bag_of_visual_words.py
```
