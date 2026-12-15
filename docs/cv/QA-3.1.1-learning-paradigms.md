# 3.1.1 Supervised, Unsupervised, and Self-Supervised Learning

Part of [3.1 Core Machine Learning Concepts](QA-3.1-core-ml-concepts.md).

The dock cameras can straighten a parcel label and measure how far a carton protrudes. The next request is to route parcels with torn or crushed labels to a worker before they reach the automatic scanner. A rule based on the number of strong edges works on some tears. It also sends good labels printed with dense barcodes to review and misses crushed labels with low contrast. The team has photos and inspection records. What can a program learn from those records, and how will the team know it will work on tomorrow's parcels?

## 3.1.1.1 Learning from inspection decisions

Start with one parcel. The photograph is the input, written `x`. The worker's inspection decision, `clear` or `review`, is the **target**, written `y`. In **supervised learning**, the training data supplies both. The model can compare its prediction with `y`, measure how wrong it was using a **loss**, and change its adjustable values, or **parameters**, to reduce that loss. Predicting a category such as `review` is **classification**. Predicting a numeric quantity, such as the width of a crease in millimeters measured by a worker, is **regression**. Both are supervised if the desired answers come with the examples.

## 3.1.1.2 Finding patterns in the photo archive

Suppose only a few photos have been inspected. The team can still describe each photo with numbers called **features**. Two simple ones are the fraction of pixels labeled as edges and the fraction of the image saturated by glare. A **clustering** method groups examples whose feature values are close. It could gather shiny wraps into one group and dark labels into another, revealing a capture problem that the edge rule missed. This is **unsupervised learning**. The grouping is judged by the structure in the inputs, with no inspection verdict in the objective. A cluster may contain both damaged and sound parcels if glare is the stronger signal. A cluster ID describes which inputs were grouped together and needs separate evidence before it can drive routing.

## 3.1.1.3 Making a target from the image

There is also a way to use unlabeled photos while still training on input–target pairs. Cover part of a label image, feed the visible patches to a model, and use the original pixels in the covered patch as the target. This is **self-supervised learning** because the training target comes from the example itself. Reconstructing one hidden barcode patch teaches the model to use its surroundings. It never tells the model whether the parcel should be sent to a worker. One practical sequence is to learn a numerical description of photos this way, then use inspected examples to train or adapt a classifier on top of it. The masked autoencoder paper cited below demonstrates the masked-image objective. The dock application here is hypothetical.

Both clustering and masked reconstruction can use the same unlabeled archive. The useful distinction is where the objective comes from. Clustering looks for structure among examples. Masked reconstruction creates a prediction task within each example.

| The dock wants to... | Training signal | Approach |
| --- | --- | --- |
| Route parcels from inspection examples | The recorded worker verdict for each photo | Supervised |
| Discover recurring capture conditions | Similarity among input features | Unsupervised clustering |
| Learn image features from the photo archive | Original content hidden from the model during training | Self-supervised |

The distinction becomes important when the team reports a result. A model may be good at reconstructing patches while being poor at routing parcels. The routing experiment needs verdicts and a clear answer to which parcels the model has already seen.

## 3.1.1.4 Try it yourself

The warehouse asks a model to predict whether two crops came from the same photo, generating both crops from the archive. What makes that self-supervised? What extra evidence would let it predict label damage?

**Solution**

The source photo supplies the answer to the crop task. Predicting label damage needs a way to connect the learned features to that decision, such as a supervised fit on worker verdicts.

Continue to [3.1.2 Train, Validation, Test, and Cross-Validation](QA-3.1.2-train-validation-test-and-cross-validation.md).

## Sources

- Gareth James, Daniela Witten, Trevor Hastie, Robert Tibshirani, and Jonathan Taylor, [*An Introduction to Statistical Learning with Applications in Python*](https://link.springer.com/book/10.1007/978-3-031-38747-0), 2023, Chapters 2, 5, and 6. Covers supervised and unsupervised learning, squared-error bias and variance, resampling, and ridge regularization.
- Kaiming He et al., [“Masked Autoencoders Are Scalable Vision Learners”](https://arxiv.org/abs/2111.06377), arXiv v3, December 2021, Section 3. Describes masking image patches and training to reconstruct their pixels from the visible patches.

Verified on: 2026-12-15
