# Chapter - CNNs and Computer Vision

*Supplementary chapter prepared for the BWXT Data Science Workforce Training Pilot. This material is original to the program and is not derived from Automate the Boring Stuff with Python; it is written in a similar tone for continuity with the other chapters.*

## About this chapter

So far, you have learned how to prepare features, summarize datasets, choose algorithm families, and think about regression, classification, and clustering. Those skills are useful for many types of data.

This chapter focuses on one important type of data: **images**.

Images are common in manufacturing, inspection, and quality workflows. A model might inspect weld images, find cracks, classify defect types, measure damaged regions, or decide whether a part should be sent for review.

This chapter introduces **Convolutional Neural Networks**, or **CNNs**, and the computer vision tasks they are often used for.

By the end of this chapter, you should be able to:

- Describe tensors and typical shapes for image batches (**N×C×H×W** vs **H×W×C**).
- Recognize why **weight initialization** (zeros vs scale, Xavier/He) affects training stability.
- Explain perceptrons, neurons, hidden layers, activation functions, loss functions, backpropagation, and gradient descent.
- Describe why CNNs are useful for image data.
- Understand the difference between image classification, object detection, and image segmentation.
- Recognize common architectures for each task type.
- Explain tradeoffs among common computer vision architectures.
- Update a loss function choice based on a practical use case.

## Why images are different

A spreadsheet row may have a small number of columns:


| weld_id | voltage | travel_speed | defect_area |
| ------- | ------- | ------------ | ----------- |
| W001    | 22.1    | 4.8          | 0.0         |


An image is different. A grayscale image is a grid of pixel values. A color image usually has three channels: red, green, and blue.

For example, a small grayscale image might have shape:

```text
height = 224
width = 224
channels = 1
```

That is:

```text
224 * 224 * 1 = 50,176 pixel values
```

A color image with three channels has:

```text
224 * 224 * 3 = 150,528 pixel values
```

Images have spatial structure. Nearby pixels are related. Edges, textures, corners, and shapes matter. CNNs are designed to learn from that structure.

## Tensors and arrays of different sizes

In deep learning code, **images, weights, and activations are usually stored as *tensors***: multi-dimensional arrays of numbers with a fixed **shape** (length along each axis).

Think of the **rank** (number of axes) and the **size** along each axis:


| Rank | Informal name | Example shape       | Example meaning in vision                                                            |
| ---- | ------------- | ------------------- | ------------------------------------------------------------------------------------ |
| 0    | Scalar        | `()`                | One number, such as a loss value                                                     |
| 1    | Vector        | `(5,)`              | Five scores after a small layer                                                      |
| 2    | Matrix        | `(3, 4)`            | A batch of three vectors of length four, or a tiny grayscale patch                   |
| 3    | 3D array      | `(3, 32, 32)`       | One RGB image: **3 channels**, height **32**, width **32** (PyTorch-style **C×H×W**) |
| 4    | 4D array      | `(16, 3, 224, 224)` | **16** images, **3** channels, **224×224** pixels (**N×C×H×W**, common in PyTorch)   |


**Channel order** depends on the library:

- **PyTorch** CNNs usually expect **NCHW**: batch, channels, height, width.
- **NumPy** plots and many image files are often **HWC**: height, width, channels.

You must **reshape or permute** if you convert between conventions.

### Small tensors in plain Python (intuition)

A nested list can represent a 2×3 “matrix” (two rows, three columns):

```python
rows = 2
cols = 3
small = [[10 * r + c for c in range(cols)] for r in range(rows)]
# [[0, 1, 2], [10, 11, 12]]
```

That idea extends to more dimensions, but real models use **NumPy** or **PyTorch** so shapes, broadcasting, and hardware acceleration are manageable.

### NumPy: shape and common constructors

```python
import numpy as np

a = np.zeros((2, 3))              # 2×3 matrix of zeros
b = np.ones((4,))                  # length-4 vector of ones
c = np.random.randn(3, 3, 3)       # 3×3×3 random values (e.g. a tiny 3-channel volume)
print(a.shape, b.shape, c.shape)
```

### PyTorch: tensors for CNN inputs

In PyTorch, `torch.Tensor` objects are the usual type for training. Examples of **different sizes**:

```python
import torch

# Vector of 10 scores (logits for 10 classes)
scores = torch.randn(10)

# One grayscale image: 1 channel, height 28, width 28 (MNIST-style)
gray_one = torch.zeros(1, 28, 28)

# Mini-batch of 32 RGB images, 64×64 (N, C, H, W)
batch = torch.randn(32, 3, 64, 64)

print(scores.shape, gray_one.shape, batch.shape)
```

### Reshaping (same total number of elements)

Changing **shape** does not change how many numbers you have, only how they are grouped. A length-`12` vector can become `3×4` or `2×2×3`:

```python
import torch

x = torch.arange(12, dtype=torch.float32)      # 12 elements
y = x.view(3, 4)                                 # 3×4 matrix
z = x.reshape(2, 2, 3)                          # 2×2×3 tensor
# view/reshape require total size to match: 12 = 3*4 = 2*2*3
```

Use `**view**` when memory is contiguous; use `**reshape**` when you want a safe choice that may copy if needed. In image pipelines, reshaping often appears when converting between flattened vectors and feature maps.

For this chapter, the key habit is to **always know your tensor shape** (especially **N, C, H, W**) before passing data into a convolution or plotting it.

## What is a neural network?

A **neural network** is a model made of connected layers.

Each layer receives numbers, transforms them, and passes new numbers to the next layer.

A simple network can be described like this:

```text
input features -> hidden layer -> output prediction
```

For an image model:

```text
image pixels -> feature learning layers -> prediction
```

Neural networks are flexible. They can model complex patterns, but they usually require more data, more computation, and more careful training than simpler models.

## Perceptrons and neurons

A **perceptron** is one of the simplest building blocks of neural networks.

It takes input values, multiplies each by a weight, adds a bias, and produces an output.

For example:

```text
score = weight_1 * input_1
      + weight_2 * input_2
      + weight_3 * input_3
      + bias
```

In Python-like form:

```python
score = w1 * x1 + w2 * x2 + w3 * x3 + bias
```

The weights control how much each input matters. The bias shifts the score up or down.

A **neuron** in a modern neural network usually means this same idea plus an activation function:

```text
neuron output = activation(weighted sum + bias)
```

For example, one neuron might combine image measurements such as:

- Average brightness.
- Pixel contrast.
- Edge strength.

Early neural network layers learn simple patterns. Later layers can combine those patterns into more complex ideas.

## Hidden layers

A **hidden layer** is a layer between the input and output.

It is called hidden because you do not directly provide labels for each hidden layer. The model learns internal representations during training.

For example:

```text
input layer -> hidden layer 1 -> hidden layer 2 -> output layer
```

In an image model, hidden layers might learn:


| Layer depth   | Possible learned pattern                                      |
| ------------- | ------------------------------------------------------------- |
| Early layers  | Edges, corners, simple textures                               |
| Middle layers | Curves, repeated patterns, local shapes                       |
| Later layers  | Defect-like regions, object parts, high-level visual patterns |


You usually do not hand-code these hidden features. The model learns them from data.

## Activation functions

An **activation function** transforms a neuron's raw score.

Without activation functions, many layers would behave like one large linear model. Activation functions allow neural networks to learn nonlinear patterns.

Common activation functions include:


| Activation           | Common use                                                      | Basic behavior                                        |
| -------------------- | --------------------------------------------------------------- | ----------------------------------------------------- |
| Linear (identity)    | Output layer in regression or as a "no activation" pass-through | Returns the input unchanged                           |
| ReLU                 | Hidden layers                                                   | Keeps positive values, turns negative values into `0` |
| Soft ReLU (softplus) | Hidden layers when a smooth ReLU-like curve is useful           | Positive, smooth approximation to ReLU                |
| Hard threshold       | Rare in end-to-end training                                     | Binary step; not differentiable at the jump           |
| Sigmoid              | Binary probability-like output                                  | Maps values to `0` through `1`                        |
| Tanh                 | Some hidden layers                                              | Maps values to `-1` through `1`                       |
| Softmax              | Multi-class output                                              | Converts class scores into class probabilities        |


## ReLU

**ReLU** stands for Rectified Linear Unit.

```text
ReLU(x) = max(0, x)
```

In Python:

```python
def relu(x):
    return max(0, x)


print(relu(-3))
print(relu(5))
```

Output:

```text
0
5
```

ReLU is common in hidden layers because it is simple and works well in many deep networks.

## Linear (identity)

A **linear** activation is the identity map: the neuron's output is exactly its pre-activation input. It is also called the **identity** activation.

```text
linear(x) = x
```

In Python:

```python
def linear(x):
    return x


print(linear(-2.5))
print(linear(7))
```

Output:

```text
-2.5
7
```

Using linear activations everywhere would stack into one large linear transform. In practice, linear is used where you deliberately want no nonlinearity (for example, some output heads in a larger model).

## Soft ReLU (softplus)

**Soft ReLU** often means **softplus**, a smooth function that behaves like ReLU for large positive inputs but rounds the corner at zero. It is always positive and differentiable everywhere, which can help in some optimization settings.

```text
softplus(x) = ln(1 + exp(x))
```

In Python:

```python
import math


def soft_relu(x):
    """Softplus, a common 'soft' ReLU-style activation."""
    return math.log(1 + math.exp(x))


print(round(soft_relu(-5), 6))
print(round(soft_relu(0), 6))
print(round(soft_relu(3), 6))
```

Output (rounded):

```text
0.006692
0.693147
3.048587
```

For large negative `x`, `math.exp(x)` underflows and you can use a stable form `x + math.log1p(math.exp(-x))` when `x` is a NumPy or PyTorch tensor. Libraries implement this for you in `torch.nn.Softplus` and similar.

## Hard threshold

A **hard threshold** (step) maps the score to two values depending on a cutoff. A common convention uses zero:

```text
hard_threshold(x) = 1 if x >= 0 else 0
```

In Python:

```python
def hard_threshold(x):
    return 1 if x >= 0 else 0


print(hard_threshold(-0.1))
print(hard_threshold(0))
print(hard_threshold(2))
```

Output:

```text
0
1
1
```

Hard thresholds are **not** used like ReLU inside standard backpropagation networks because the gradient is zero almost everywhere (and undefined at the jump), so learning does not flow through the input. Perceptron-style training rules are a separate historical case. Some modern networks use softened or stochastic versions instead.

## Tanh

The **hyperbolic tangent** squashes values into the interval `-1` through `1`, centered at zero. It is sometimes used in hidden layers when zero-centered outputs are desired (unlike sigmoid, which centers near `0.5`).

```text
tanh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))
```

In Python (scalar form with `math`):

```python
import math


def tanh(x):
    return math.tanh(x)


print(tanh(0))
print(round(tanh(1), 6))
print(round(tanh(-2), 6))
```

Output:

```text
0.0
0.761594
-0.964028
```

Tanh can suffer from **vanishing gradients** when inputs are very large in magnitude, because the slope of tanh approaches zero in the tails.

## Sigmoid

The **sigmoid** function maps any input to a value between `0` and `1`.

It is often used for binary classification outputs.

```python
import math


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


print(sigmoid(0))
print(sigmoid(2))
```

Output:

```text
0.5
0.8807970779778823
```

If a model outputs `0.88` for "defective," you might interpret that as a high probability-like score.

## Softmax

**Softmax** converts several class scores into values that add up to `1`.

It is commonly used for multi-class classification.

For example, a model might output raw scores:

```text
no_defect: 1.2
porosity: 2.5
crack: 0.4
```

After softmax, the values might look like probabilities:

```text
no_defect: 0.20
porosity: 0.73
crack: 0.07
```

The model would predict `porosity` because it has the highest value.

## What is a CNN?

A **Convolutional Neural Network**, or **CNN**, is a neural network designed for image-like data.

CNNs use **convolutional layers** to scan small filters across an image.

Instead of treating every pixel as unrelated, a CNN learns local visual patterns such as:

- Edges.
- Corners.
- Bright or dark spots.
- Textures.
- Cracks.
- Porosity-like patterns.

The same filter is reused across the image. This helps the model recognize a pattern no matter where it appears.

## Convolutional filters

A **filter**, sometimes called a **kernel**, is a small grid of weights.

For example, a `3 x 3` filter looks at one small region of an image at a time:

```text
pixel window:
12  15  18
10  14  20
 8  11  17
```

The filter slides across the image and produces a new feature map.

Early filters might learn edge detectors. Later filters combine earlier patterns into larger visual structures.

## Pooling

**Pooling** reduces the size of feature maps.

One common type is **max pooling**, which keeps the largest value in a small region.

For example:

```text
2 x 2 region:
1  4
3  2

max pooled value = 4
```

Pooling can help by:

- Reducing computation.
- Making the model less sensitive to small shifts.
- Keeping strong visual signals.

Pooling can also discard detail. That matters for tasks such as segmentation, where exact boundaries are important.

## A typical CNN classifier

A simple CNN classifier might look like this:

```text
image
-> convolution + ReLU
-> pooling
-> convolution + ReLU
-> pooling
-> dense layer
-> output class
```

For weld image classification, the output might be:

```text
no_defect, porosity, crack, undercut
```

The model is not told exactly which pixels form a crack unless the training labels include that information. For ordinary image classification, it only learns from the image-level label.

## Training a neural network

Training means adjusting weights so the model makes better predictions.

A training loop usually follows this pattern:

1. Give the model a batch of examples.
2. Make predictions.
3. Calculate a loss.
4. Use backpropagation to calculate how each weight affected the loss.
5. Use gradient descent to update the weights.
6. Repeat for many batches.

## Weight initialization

Before training starts, every **weight** and **bias** must have some starting value. That choice is **weight initialization**. Good initialization helps optimization: the network can learn quickly. Poor initialization can mean **flat loss**, **NaNs**, or **very slow** training.

### Why the starting point matters

- **All weights zero (or identical):** Symmetric layers output the same thing; gradients to each neuron can be identical, so the network may **fail to break symmetry** and learn diverse features.
- **Too large:** Activations and gradients can **explode** layer by layer (numbers grow out of control).
- **Too small:** Activations and gradients can **shrink** toward zero in deep networks (**vanishing** signals), especially with saturating activations.

Deep learning libraries therefore use **random** initialization, usually drawn from a distribution scaled to the **layer width** (fan-in / fan-out).

### Common schemes (names students see in docs)


| Name                              | Typical use                         | Idea in one line                                                                                                                     |
| --------------------------------- | ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| **Uniform / normal, small scale** | Older demos, simple nets            | Random values with small variance so signals stay moderate at the start.                                                             |
| **Xavier / Glorot**               | Layers with **tanh** or **sigmoid** | Variance scales like **1 / fan_in** (or a fan-in/fan-out average) so linear layers roughly preserve signal scale early in training.  |
| **He / Kaiming**                  | Layers with **ReLU** and deep CNNs  | Slightly larger variance than Xavier because ReLU **zeros out** half the activations on average; matches common modern CNN defaults. |


You rarely set these formulas by hand in production. In **PyTorch**, `nn.Linear` and `nn.Conv2d` use **Kaiming uniform** (He) for ReLU-style defaults unless you change them; other modules may differ. What matters pedagogically is: **initialization is not arbitrary**—it is tuned so forward passes and gradients stay in a usable numeric range at step zero.

### Bias initialization

**Biases** are often initialized to **zero** (or a small positive value for ReLU so units can “turn on”). That is usually less critical than weight scaling.

### Transfer learning

When you **load pretrained weights**, you are *not* using random initialization for those layers—the file supplies the starting point. Only **new** heads or unfrozen layers rely on fresh initialization or fine-tuning defaults.

### Tiny Python illustration (concept only)

```python
import math

fan_in = 256
fan_out = 128
# Xavier / Glorot-style scale (variance ~ 2 / (fan_in + fan_out) for normal in many APIs)
std_xavier = math.sqrt(2.0 / (fan_in + fan_out))
# He / Kaiming-style scale for ReLU (variance ~ 2 / fan_in for normal in PyTorch kaiming_uniform_)
std_he = math.sqrt(2.0 / fan_in)
```

In practice, call your framework’s built-in initializer (for example `reset_parameters` on a layer, or `nn.init.kaiming_normal_` / `xavier_uniform_` in PyTorch) rather than pasting formulas by hand.

## Loss functions

A **loss function** measures how wrong the model is.

The model tries to make the loss smaller during training.

Different tasks need different loss functions.


| Task                       | Common loss function                                          |
| -------------------------- | ------------------------------------------------------------- |
| Binary classification      | Binary cross entropy                                          |
| Multi-class classification | Categorical cross entropy or sparse categorical cross entropy |
| Regression                 | Mean squared error or mean absolute error                     |
| Object detection boxes     | Smooth L1, GIoU, DIoU, or CIoU loss                           |
| Segmentation masks         | Cross entropy, Dice loss, focal loss, or combinations         |


Loss is not the same as the final business metric. A model may train with cross entropy but be judged by recall, precision, F1 score, or missed-defect rate.

## Binary cross entropy

**Binary cross entropy** is common when the target has two classes.

Example:

```text
target: defective or not_defective
```

If the true label is `defective`, the model should output a high probability for `defective`.

Binary cross entropy penalizes confident wrong predictions more than uncertain wrong predictions.

### Why code often clips predictions with a tiny ε (epsilon)

The usual formula uses the predicted probability `p` (between `0` and `1`) and the true label `y` (often `0` or `1`):

```text
loss = -( y * log(p) + (1 - y) * log(1 - p) )
```

If `p` is **exactly** `0` or `1`, then `log(p)` or `log(1 - p)` involves `log(0)`, which is undefined (treats as negative infinity in the limit). That causes **numerical overflow**, **NaNs**, and broken gradients during training.

So implementations **clip** `p` into a safe interval before taking logs, for example:

```text
p_clipped = min(max(p, ε), 1 - ε)
```

with a very small positive **ε**, such as `1e-7` or `1e-12`. That keeps `p_clipped` away from `0` and `1` so the logarithms stay finite. The model still learns: extreme predictions are almost unchanged, but the computation stays stable.

This ε is a **numerical stability** trick, not a change to the idea of cross entropy.

## Categorical cross entropy

**Categorical cross entropy** is common when the target has more than two classes.

Example:

```text
target: no_defect, porosity, crack, or undercut
```

The model outputs one score for each class. The loss is smaller when the model gives high probability to the correct class.

## Mean squared error

**Mean squared error**, or **MSE**, is common for regression.

For example, if a model predicts defect length:

```text
true length = 5.0 mm
predicted length = 7.0 mm
error = 2.0 mm
squared error = 4.0
```

MSE penalizes large errors strongly because errors are squared.

## Backpropagation

**Backpropagation** is the process neural networks use to calculate how each weight contributed to the loss.

It works backward from the output layer through the hidden layers.

For example:

```text
loss -> output layer -> hidden layer 2 -> hidden layer 1 -> input-side weights
```

Backpropagation answers a question:

> If this weight changed slightly, would the loss go up or down?

That information is called a **gradient**.

You do not usually write backpropagation by hand. Libraries such as PyTorch, TensorFlow, and Keras calculate gradients automatically.

## Gradient descent

**Gradient descent** updates model weights in the direction that reduces loss.

The basic idea:

```text
new weight = old weight - learning_rate * gradient
```

The **learning rate** controls how large each update is.

If the learning rate is too small:

- Training may be very slow.
- The model may take a long time to improve.

If the learning rate is too large:

- Training may become unstable.
- The loss may bounce around or get worse.

Gradient descent and backpropagation work together. Backpropagation calculates gradients. Gradient descent uses those gradients to update weights.

## Updating a loss function for a use case

Choosing a loss function is not only a math decision. It should match the use case.

Suppose you train a weld image classifier with four classes:

```text
no_defect, porosity, crack, undercut
```

If all classes are balanced and mistakes have similar cost, ordinary cross entropy may be a reasonable starting point.

But real inspection datasets are often imbalanced. `no_defect` may be common, while `crack` may be rare and important.

In that case, ordinary cross entropy might allow the model to perform well overall while missing rare cracks.

## Use case: rare critical defects

Use case:

> Missing a crack is much worse than incorrectly flagging a clean weld for review.

Possible loss update:

```text
Use weighted cross entropy with a larger class weight for crack.
```

For example:

```python
class_weights = {
    'no_defect': 1.0,
    'porosity': 2.0,
    'undercut': 2.0,
    'crack': 5.0,
}
```

The exact weights should be chosen through validation, domain review, and error analysis. Higher weight for `crack` tells the model that crack mistakes are more costly.

Tradeoff:

- Recall for cracks may improve.
- False alarms may increase.
- Overall accuracy may decrease.

That may be acceptable if safety or quality risk makes missed cracks expensive.

## Use case: tiny defects in segmentation

Use case:

> The model must outline small defect regions, but most pixels are background.

If almost every pixel is background, ordinary pixel-wise cross entropy may encourage the model to predict background too often.

Possible loss update:

```text
Use Dice loss, focal loss, or a combination of cross entropy and Dice loss.
```

Dice loss focuses on overlap between the predicted mask and the true mask.

Focal loss focuses more attention on hard examples and less on easy examples.

Tradeoff:

- Small defect regions may be detected better.
- Training may be more sensitive to parameters.
- The model may require careful threshold tuning.

## Loss function decision table


| Use case                          | Starting loss        | Updated loss choice                  | Why                                        |
| --------------------------------- | -------------------- | ------------------------------------ | ------------------------------------------ |
| Balanced binary classification    | Binary cross entropy | Binary cross entropy                 | Classes and error costs are similar        |
| Rare critical defect class        | Cross entropy        | Weighted cross entropy or focal loss | Penalizes missing important rare defects   |
| Multi-class defect classification | Cross entropy        | Weighted cross entropy               | Helps when class counts or costs differ    |
| Bounding box regression           | Smooth L1            | GIoU, DIoU, or CIoU                  | Better matches box overlap and geometry    |
| Small segmentation masks          | Pixel cross entropy  | Dice loss or cross entropy plus Dice | Handles small foreground regions better    |
| Noisy labels                      | Cross entropy        | Label smoothing or robust loss       | Reduces overconfidence on uncertain labels |


Changing the loss function should be tested. A better loss should improve the metric that matters on validation data, not just make the training curve look different.

## Computer vision task types

Image models can solve different kinds of problems.

Three common task types are:

- **Image classification**.
- **Object detection**.
- **Image segmentation**.

They answer different questions.


| Task                 | Question answered                            | Output                   |
| -------------------- | -------------------------------------------- | ------------------------ |
| Image classification | What is in this image?                       | One or more class labels |
| Object detection     | What objects are present and where are they? | Boxes plus class labels  |
| Image segmentation   | Which pixels belong to each class or object? | Pixel-level masks        |


## Image classification

**Image classification** assigns a label to an entire image.

Example:

```text
input: weld_001.png
output: porosity
```

Classification is useful when:

- One label per image is enough.
- You need a simpler annotation process.
- You only need to know whether an image should be routed for review.

Classification has limitations:

- It does not show where the defect is.
- It can struggle if multiple defects appear in one image.
- It may learn shortcuts from backgrounds, lighting, or fixtures.

## Common classification architectures


| Architecture       | Main idea                                            | Strengths                                        | Weaknesses                                       |
| ------------------ | ---------------------------------------------------- | ------------------------------------------------ | ------------------------------------------------ |
| LeNet              | Early small CNN                                      | Simple, good for teaching                        | Too small for complex modern images              |
| AlexNet            | Deeper CNN that helped popularize deep vision models | Historically important, stronger than early CNNs | Large and mostly replaced by newer models        |
| VGG                | Repeated small convolutions                          | Simple structure, easy to understand             | Many parameters; can be slow and memory-heavy    |
| ResNet             | Skip connections help train deep networks            | Strong baseline, stable deep training            | Larger versions can be computationally expensive |
| EfficientNet       | Balances depth, width, and resolution                | Good accuracy-to-compute tradeoff                | More complex design                              |
| Vision Transformer | Uses attention instead of only convolutions          | Strong with large datasets and pretraining       | Often needs more data and compute                |


For many practical projects, a pretrained ResNet or EfficientNet is a strong starting point.

## Object detection

**Object detection** finds objects and draws boxes around them.

Example:

```text
input: weld_001.png
output:
    class = crack
    box = x, y, width, height
```

Object detection is useful when:

- You need to know where an object or defect is.
- An image may contain multiple defects.
- A bounding box is detailed enough for the workflow.

Object detection has limitations:

- Box annotations take more time than image labels.
- Boxes are less precise than segmentation masks.
- Small objects can be difficult to detect.
- Models can be more complex to train and evaluate.

## Common object detection architectures

Object detectors are often grouped into two-stage and one-stage approaches.

### Two-stage detectors

Two-stage detectors first propose possible object regions, then classify and refine them.

Common examples:

- R-CNN.
- Fast R-CNN.
- Faster R-CNN.
- Mask R-CNN, when extended with masks.

Strengths:

- Often accurate.
- Can work well when precise localization matters.
- Good for many object sizes when tuned properly.

Weaknesses:

- Usually slower than one-stage detectors.
- More complex pipeline.
- May be heavier for deployment on limited hardware.

### One-stage detectors

One-stage detectors predict boxes and classes in one pass.

Common examples:

- YOLO.
- SSD.
- RetinaNet.

Strengths:

- Often fast.
- Good for real-time or near-real-time workflows.
- Simpler prediction pipeline.

Weaknesses:

- May trade some accuracy for speed.
- Small objects can be challenging.
- Requires careful threshold and anchor or matching choices, depending on the model.

### Transformer-based detectors

Transformer-based detectors use attention mechanisms.

Common example:

- DETR.

Strengths:

- Can simplify parts of the detection pipeline.
- Avoids some hand-designed anchor settings.
- Can model global relationships in the image.

Weaknesses:

- May need more data or pretraining.
- Can be slower or harder to tune.
- Training behavior may differ from traditional detectors.

## Image segmentation

**Image segmentation** assigns a class to pixels.

Instead of one label or one box, the model outputs a mask.

Example:

```text
input: weld_001.png
output: pixels belonging to crack
```

Segmentation is useful when:

- You need exact defect shape or area.
- You need measurements from the detected region.
- Boundaries matter.
- Defects are irregularly shaped.

Segmentation has limitations:

- Pixel-level annotations are time-consuming.
- Small label errors can affect training.
- Models can require more memory.
- Evaluation can be more complex.

## Types of segmentation

There are several segmentation task types:


| Type                  | Meaning                                     | Example                                           |
| --------------------- | ------------------------------------------- | ------------------------------------------------- |
| Semantic segmentation | Assign each pixel a class                   | All crack pixels are labeled `crack`              |
| Instance segmentation | Separate individual objects                 | Crack 1 and crack 2 are separate objects          |
| Panoptic segmentation | Combines semantic and instance segmentation | Background classes plus separate object instances |


For inspection workflows, semantic segmentation may be enough if you only need defect area. Instance segmentation is useful if you need to count separate defects.

## Common segmentation architectures


| Architecture | Main idea                                        | Strengths                                                             | Weaknesses                             |
| ------------ | ------------------------------------------------ | --------------------------------------------------------------------- | -------------------------------------- |
| FCN          | Fully convolutional network for pixel prediction | Foundational, simpler than many later methods                         | Coarse outputs without refinement      |
| U-Net        | Encoder-decoder with skip connections            | Strong for medical and industrial images, works with smaller datasets | Can require memory for large images    |
| DeepLab      | Uses atrous/dilated convolutions for context     | Good boundary and context handling                                    | More complex architecture              |
| Mask R-CNN   | Detection plus instance masks                    | Good when separate object instances matter                            | Heavier and needs box/mask annotations |
| SegFormer    | Transformer-based segmentation                   | Strong modern performance                                             | May need more compute and pretraining  |


U-Net is a common starting point when you need pixel-level masks for industrial or scientific images.

## Choosing the right vision task

Start with the question the user needs answered.


| Need                                     | Task type                                 |
| ---------------------------------------- | ----------------------------------------- |
| "Does this image contain a defect?"      | Classification                            |
| "What type of defect is shown?"          | Classification                            |
| "Where is the defect roughly located?"   | Object detection                          |
| "How many defects are present?"          | Object detection or instance segmentation |
| "What is the exact defect area?"         | Segmentation                              |
| "Which pixels are crack vs. background?" | Segmentation                              |


Do not choose segmentation just because it sounds more advanced. If an image-level label is enough, classification may be faster, cheaper, and easier to maintain.

## Architecture tradeoffs

When choosing an architecture, consider the full workflow.


| Tradeoff                      | Classification | Detection           | Segmentation    |
| ----------------------------- | -------------- | ------------------- | --------------- |
| Annotation cost               | Lowest         | Medium              | Highest         |
| Output detail                 | Lowest         | Medium              | Highest         |
| Training complexity           | Often lowest   | Medium to high      | High            |
| Inference speed               | Often fastest  | Depends on detector | Often slower    |
| Good for locating defects     | No             | Yes, with boxes     | Yes, with masks |
| Good for measuring exact area | No             | Approximate         | Yes             |


The best architecture is the simplest one that answers the real question well enough.

## Common mistakes

Here are a few traps to avoid:

- **Using classification when location matters.** A class label does not tell you where the defect is.
- **Using segmentation when a label is enough.** Pixel masks are expensive to label and maintain.
- **Ignoring class imbalance.** Rare defects may need weighted loss, focal loss, more data, or threshold tuning.
- **Choosing a loss function without considering the use case.** The loss should support the metric and mistake costs that matter.
- **Trusting training loss alone.** A low training loss does not prove the model works on new images.
- **Ignoring annotation quality.** Bad boxes or masks can limit model performance.
- **Comparing architectures unfairly.** Use the same train, validation, and test splits when comparing models.
- **Overlooking deployment constraints.** A highly accurate model may be too slow or too large for the production environment.

## A practical CNN workflow

When starting a computer vision project, use a repeatable workflow.

1. **Define the task.** Decide whether the problem is classification, detection, or segmentation.
2. **Inspect the images.** Check resolution, lighting, focus, file types, and artifacts.
3. **Inspect labels.** Check class balance, annotation consistency, and missing labels.
4. **Choose a starting architecture.** Use a simple baseline or a pretrained model.
5. **Choose the loss function.** Match the task and use case.
6. **Train on a small baseline.** Confirm the pipeline works before scaling up.
7. **Evaluate with the right metric.** Use recall, precision, F1, IoU, mAP, Dice, or another appropriate measure.
8. **Review errors with domain experts.** Look at false negatives, false positives, and confusing examples.
9. **Adjust data, loss, thresholds, or architecture.** Make changes based on evidence.
10. **Document decisions.** Record why the model, loss, metric, and architecture were chosen.

## Summary

CNNs are neural networks designed for image data. They use convolutional filters to learn local visual patterns such as edges, textures, and defect-like shapes. A CNN is built from components such as neurons, hidden layers, activation functions, loss functions, backpropagation, and gradient descent.

Loss functions guide training by measuring how wrong the model is. The loss should match the task and the use case. Binary cross entropy, categorical cross entropy, mean squared error, Smooth L1, Dice loss, focal loss, and weighted cross entropy are common choices. When defects are rare or costly to miss, the loss function may need to be updated with class weights, focal loss, or overlap-based losses.

Image classification predicts labels for whole images. Object detection predicts boxes and labels. Image segmentation predicts pixel-level masks. Classification is usually cheaper and simpler. Detection gives location. Segmentation gives the most detail but usually requires the most annotation effort and model complexity.


| Topic                 | Key ideas                                                                                                                                                               |
| --------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Tensor                | Multi-dimensional array of numbers; vision shapes include **NCHW** (PyTorch) vs **HWC** (many images)                                                                   |
| Weight initialization | Starting values for weights/biases; bad init can cause symmetry, vanishing, or exploding signals; **Xavier/Glorot** and **He/Kaiming** scale random init by layer width |
| Perceptron / neuron   | Weighted inputs plus bias, usually followed by activation                                                                                                               |
| Hidden layer          | Internal learned representation between input and output                                                                                                                |
| Activation function   | Adds nonlinear behavior; examples include ReLU, softplus, tanh, sigmoid, and softmax (linear / hard threshold are special cases)                                        |
| Loss function         | Measures prediction error during training                                                                                                                               |
| Backpropagation       | Calculates gradients for model weights                                                                                                                                  |
| Gradient descent      | Updates weights to reduce loss                                                                                                                                          |
| CNN                   | Neural network designed for images using convolutional filters                                                                                                          |
| Classification        | Predicts image-level labels                                                                                                                                             |
| Object detection      | Predicts object boxes and labels                                                                                                                                        |
| Segmentation          | Predicts pixel-level masks                                                                                                                                              |
| Weighted loss         | Helps when classes or mistake costs are unequal                                                                                                                         |
| Dice / focal loss     | Useful for small objects, imbalanced masks, or hard examples                                                                                                            |


## Practice Questions

1. In your own words, what is a CNN?
2. What does a perceptron do?
3. What is the difference between a neuron and an activation function?
4. Why do neural networks need hidden layers?
5. What does ReLU do?
6. When might sigmoid be used?
7. When might softmax be used?
8. What is a loss function?
9. Why is loss not always the same as the final business metric?
10. What is backpropagation?
11. What is gradient descent?
12. What can happen if the learning rate is too large?
13. What can happen if the learning rate is too small?
14. Why might ordinary cross entropy be a poor choice for rare critical defects?
15. How could you update a loss function when missing cracks is much worse than a false alarm?
16. Why might Dice loss help with segmentation of tiny defects?
17. What is the difference between image classification and object detection?
18. What is the difference between object detection and image segmentation?
19. Name two common image classification architectures.
20. Name two common object detection architectures.
21. Name two common segmentation architectures.
22. What is one strength and one weakness of ResNet?
23. What is one strength and one weakness of YOLO?
24. What is one strength and one weakness of U-Net?
25. Which task type would you choose if you only need to know whether an image contains a defect?
26. Which task type would you choose if you need a bounding box around each defect?
27. Which task type would you choose if you need exact defect area?
28. Why are segmentation labels usually more expensive than classification labels?
29. What deployment constraints might affect architecture choice?
30. Create a short checklist for choosing between classification, detection, and segmentation for a new inspection dataset.
31. In your own words, what is a tensor? What information does its `shape` give you?
32. What does **NCHW** mean, and how does it differ from **HWC**?
33. If you have a vector of 12 numbers, what are two different tensor shapes you could reshape it into (without dropping values)?
34. Why is initializing all weights to zero usually a bad idea for a hidden layer?
35. In one sentence, what problem do **Xavier** and **He** initialization try to prevent at the start of training?

