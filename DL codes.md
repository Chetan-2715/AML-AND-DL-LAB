# README

## expt 1:
```python
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

dataset = datasets.MNIST(root='data', train=True, transform=transforms.ToTensor(), download=True)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

for x, y in loader: 
    print(x.shape, y)
    break
```

## expt 2:
```python
import torchvision
from torch.utils.data import random_split

data = torchvision.datasets.CIFAR10(root="./data", train=True, download=True)
train_data, val_data = random_split(data, [40000, 10000])  # 80% - 20%
print(len(train_data), len(val_data))
```

## expt 3:
```python
import torch

# Actual and predicted values
y_true = torch.tensor([8.0, 10.0, 6.0])
y_pred = torch.tensor([2.0, 5.0, 117.0])

# MSE
mse = torch.mean((y_true - y_pred) ** 2)

# MAE
mae = torch.mean(torch.abs(y_true - y_pred))

print("MSE:", mse.item())
print("MAE:", mae.item())
```

## expt 4 and 5:
```python
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import smart_resize

# Load sample dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train, x_test = x_train/255.0, x_test/255.0

# Reshape x_train and x_test to include the channel dimension (for Conv2D layers)
x_train = x_train[..., tf.newaxis]
x_test = x_test[..., tf.newaxis]

# --- CNN Model ---
cnn = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),  # Updated input_shape for MNIST
    layers.MaxPooling2D(), 
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])
cnn.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
cnn.fit(x_train, y_train, epochs=2)

# --- Transfer Learning Model ---
# Preprocess MNIST for MobileNetV2: resize to 32x32 and convert to 3 channels
x_train_resized = tf.image.grayscale_to_rgb(tf.image.resize(x_train, (32, 32)))
x_test_resized = tf.image.grayscale_to_rgb(tf.image.resize(x_test, (32, 32)))
base = tf.keras.applications.MobileNetV2(input_shape=(32, 32, 3), include_top=False, weights='imagenet')
base.trainable = False
model = models.Sequential([
    base, 
    layers.Flatten(), 
    layers.Dense(10, activation='softmax')
])
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(x_train_resized, y_train, epochs=2)
```

## expt 6:
```python
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

data = DataLoader(datasets.MNIST('.', train=True, download=True, transform=transforms.ToTensor()), batch_size=64)
model = nn.Sequential(
    nn.Conv2d(1, 32, 3),
    nn.ReLU(),
    nn.AdaptiveAvgPool2d((1, 1)),
    nn.Flatten(),
    nn.Linear(32, 10)
)
opt = optim.Adam(model.parameters())
loss = nn.CrossEntropyLoss()

for x, y in data:
    opt.zero_grad()
    out = model(x)
    l = loss(out, y)
    l.backward()
    opt.step()
    _, pred = torch.max(out, 1)
    print("Pred:", pred[:5], " Actual:", y[:5])
    plt.imshow(x[0].squeeze(), cmap='gray')
    plt.title(f"Label: {y[0].item()}")
    plt.show()
    break
```

## expt 7 and 8:
```python
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

t = transforms.Compose([transforms.ToTensor()])
trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=t)
testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=t)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)
testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False)

model = nn.Sequential(
    nn.Conv2d(3, 32, 3), 
    nn.ReLU(), 
    nn.MaxPool2d(2),
    nn.Flatten(), 
    nn.Linear(32 * 15 * 15, 64), 
    nn.ReLU(), 
    nn.Linear(64, 10)
)
loss_fn = nn.CrossEntropyLoss()
opt = optim.Adam(model.parameters(), lr=0.001)

for x, y in trainloader: 
    opt.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()
    opt.step()
    break

correct = 0
for x, y in testloader: 
    pred = model(x).argmax(1)
    correct += (pred == y).sum().item()
    break

print("Accuracy:", correct / 64)
```
