# Text-to-Image GAN (128×128) on COCO 2017

A **conditional GAN** that draws a **128×128 colour image from a short English caption**, for example *"A red car parked beside the road"*. It is built with TensorFlow / Keras, trained from scratch on the COCO 2017 captions dataset on a Kaggle GPU, and uses a frozen **CLIP** text encoder to understand the caption.

![samples at epoch 24](results/samples_epoch_24.png)

*16 fixed test captions after 24 epochs. The same captions are shown at every stage of training.*

---

## Table of contents

1. [How the whole system works](#1-how-the-whole-system-works)
2. [Data](#2-data)
3. [Step by step with an example](#3-step-by-step-with-an-example)
   - 3.1 Caption → CLIP (tokens → vectors)
   - 3.2 Noise + caption → conditioning vector
   - 3.3 Generator, layer by layer
   - 3.4 TextAttention (query, key, value)
   - 3.5 TextAffine (caption controls the style)
   - 3.6 Discriminator and its three heads
   - 3.7 Losses with numbers
   - 3.8 One training step
4. [Training settings](#4-training-settings)
5. [Results](#5-results)
6. [What went wrong first, and how it was fixed](#6-what-went-wrong-first-and-how-it-was-fixed)
7. [How to run it](#7-how-to-run-it)
8. [Generate your own images](#8-generate-your-own-images)
9. [Limitations](#9-limitations)
10. [Future work](#10-future-work)
11. [Glossary](#11-glossary)

---

## 1. How the whole system works

```
                          ┌───────────────────────────────┐
 "A dog running on        │   CLIP text encoder (frozen)  │
  green grass"  ────────► │ tokens ─► 32×512 token vectors│
                          │          + 1×512 sentence vec │
                          └──────────────┬────────────────┘
                                         │
        128 random numbers ──────────────┤
              (noise)                    ▼
                          ┌───────────────────────────────┐
                          │          GENERATOR            │
                          │ 4×4 → 8 → 16 → 32 → 64 → 128  │
                          └──────────────┬────────────────┘
                                         ▼
                              fake image 128×128×3
                                         │
   real COCO image ─────────────────────►│
                                         ▼
                          ┌───────────────────────────────┐
                          │         DISCRIMINATOR         │
                          │ frozen EfficientNet-B0 + 3    │
                          │ small trainable heads         │
                          └──────────────┬────────────────┘
                                         ▼
              score: "is it real?" and "does it match the caption?"
                                         │
                       feedback to the generator (it improves)
```

Two networks play a game:

- The **generator** tries to make images that look real **and** match the caption.
- The **discriminator** tries to tell real photos from generated ones, and also checks whether the image matches its caption.

Because the discriminator also checks the caption, the generator is pushed to follow the text.

---

## 2. Data

| Item | Value |
|---|---|
| Dataset | COCO 2017 |
| Training images | 118,287 |
| Validation images | 5,000 |
| Captions | 5 human captions per image |
| Preprocessing | centre-crop to a square → resize to **128×128** (area interpolation) → scale pixels to **−1…1** |
| Augmentation | random left-right flip (data), random translation up to 12.5 % (discriminator input) |
| Pipeline | images decoded once and cached in RAM (about 6 GB at 128×128), `tf.data` with shuffle + prefetch |

Every time an image is used, **one of its 5 captions is picked at random**. The same photo therefore teaches the model several ways to describe it.

---

## 3. Step by step with an example

We follow one caption through the whole model:

> **"A dog running on green grass"**

### 3.1 Caption → CLIP (tokens → vectors)

We use the **text part of CLIP** (`openai/clip-vit-base-patch32`). It is **frozen**: it only reads captions and is never trained here. CLIP was trained on hundreds of millions of image–text pairs, so it already knows which words go with which looks.

**Step A: the tokenizer** cuts the text into pieces (tokens) and gives each piece an ID number. Every caption is padded or cut to exactly **32 tokens**.

| position | token (piece of text) | role |
|---|---|---|
| 0 | `<start>` | marks the beginning |
| 1 | `a` | word |
| 2 | `dog` | word |
| 3 | `running` | word |
| 4 | `on` | word |
| 5 | `green` | word |
| 6 | `grass` | word |
| 7 | `<end>` | marks the end of the caption |
| 8 – 31 | padding | filler so that every caption has 32 positions |

The output is two arrays of whole numbers:

```
input_ids       : shape (1, 32)   e.g. [49406, 320, 1929, ..., 49407, 49407, ...]
attention_mask  : shape (1, 32)   [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, ... 0]   (1 = real token, 0 = padding)
```

> The IDs above are examples (`49406` and `49407` are CLIP's start and end tokens). To see the exact values on your machine:
> ```python
> t = tokenizer(["A dog running on green grass"], max_length=32,
>               padding="max_length", truncation=True, return_tensors="tf")
> print(t["input_ids"][0])
> print(tokenizer.convert_ids_to_tokens(t["input_ids"][0]))
> ```

**Step B: the CLIP text model** reads the 32 token IDs and produces **two outputs**:

```
token vectors   (last_hidden_state) : shape (1, 32, 512)
                 → one list of 512 numbers for EACH of the 32 token positions

sentence vector (pooler_output)     : shape (1, 512)
                 → ONE list of 512 numbers for the WHOLE caption
```

- **512 is the length of each vector**, not the number of tokens. The number of tokens is 32.
- The **sentence vector** is the vector of the special **end token**. CLIP reads left to right, so each token only sees the words before it. The end token comes last, so it is the only token that has read the complete caption. CLIP was trained to use this vector as the meaning of the whole caption.
- The **token vectors** keep the meaning of every single word, which is needed for attention.

| | Token vectors | Sentence vector |
|---|---|---|
| Shape | 32 × 512 | 1 × 512 |
| Question it answers | "What does each word say?" | "What is the whole caption about?" |
| Used by | `TextAttention` in the generator | generator conditioning + discriminator |

### 3.2 Noise + caption → conditioning vector

The generator needs randomness, otherwise the same caption would always give the same image.

```
noise (128 random numbers)
sentence vector (512) ─► Dense(256) ─► LeakyReLU ─► caption part (256)

cond = [ noise (128) | caption part (256) ]      → one vector of 384 numbers
```

`cond` is given to **every block** of the generator, so the caption and the noise can influence the picture at every resolution.

### 3.3 Generator, layer by layer

```
cond (384)
  │ Dense + reshape
  ▼
4 × 4 × 512
  │ up_block(256)
  ▼
8 × 8 × 256
  │ up_block(256)
  ▼
16 × 16 × 256
  │ TextAttention  ◄── token vectors (32 × 512) + mask
  ▼
16 × 16 × 256
  │ up_block(128)
  ▼
32 × 32 × 128
  │ up_block(64)
  ▼
64 × 64 × 64
  │ up_block(32)
  ▼
128 × 128 × 32
  │ 3×3 Conv + tanh
  ▼
128 × 128 × 3   (values between −1 and 1)  →  the fake image
```

Each **`up_block`** does:

1. **Upsample ×2** (bilinear) so the picture gets twice as large.
2. Repeat **twice**: `Conv 3×3 → InstanceNorm → TextAffine → LeakyReLU`.

The generator has about **8.27 million** trainable parameters.

**Why instance normalisation?** It normalises every image on its own. Unlike BatchNorm it behaves the same during training and sampling, which removed the washed-out grey images of our first version.

### 3.4 TextAttention (query, key, value)

At 16×16 the image can look directly at the words. This is **cross-attention**: the **image asks questions** and the **words give answers**.

| Part | Comes from | Meaning |
|---|---|---|
| **Query** | the image features (1×1 conv at every pixel) | "what should this region be?" |
| **Key** | the token vectors (Dense layer) | "what is this word about?" |
| **Value** | the token vectors (Dense layer) | "what does this word contribute?" |

Shapes for our example:

```
query  : (1, 16, 16, 256)   one question per pixel position
key    : (1, 32, 256)       one key per token
value  : (1, 32, 256)       one value per token

scores    = query · key              → (1, 16, 16, 32)   every pixel vs every token
padding tokens get a huge negative score so they are ignored
weights   = softmax over the 32 tokens
context   = weights · value          → (1, 16, 16, 256)

output    = image features + gate × context
```

For example, a pixel in the lower half of the image may give most of its attention to `grass`, while a pixel near the middle may give attention to `dog`. The **`gate`** is a single number that starts at **0**, so the layer begins as "do nothing" and the model learns how much to use it. In our 64×64 run the gate stayed small (about 0.1), so most of the caption information reaches the image through `TextAffine` (next section).

### 3.5 TextAffine (the caption controls the style)

After `InstanceNorm` every channel has the same strength. `TextAffine` then sets a new strength and offset **chosen from the caption and the noise**:

```
output = x * (1 + gamma) + beta
          gamma, beta  =  Dense layers applied to cond
```

- **gamma** is a per-channel volume knob. **beta** shifts the channel.
- Different captions give different gamma and beta, so the layer outputs change.

Illustration (made-up numbers; the real ones are learned): one channel with value `0.3` after normalisation.

| Caption | gamma | beta | result `0.3 × (1+gamma) + beta` |
|---|---|---|---|
| "green grass" | 1.0 | 0.5 | **1.1**, channel strongly on |
| "night sky" | −0.8 | −0.2 | **−0.14**, channel switched off |

This is the same idea as AdaIN in StyleGAN. Its weights start at zero, so it also starts neutral. It is used in **every** conv layer (10 times in this generator), which makes it the main way the caption changes the picture.

### 3.6 Discriminator and its three heads

The discriminator is a **frozen, pretrained EfficientNet-B0** (ImageNet) plus **three small trainable heads**.

```
128×128 image
   │  EfficientNet-B0 (frozen)
   ├─► block3b_add     16×16×40    ─► head_low   (colour, edges, texture)
   ├─► block5c_add      8×8×112    ─► head_mid   (object parts and shapes)
   └─► top_activation   4×4×1280   ─► head_top   (whole scene and layout)

score = head_low + head_mid + head_top
```

**Why three heads?** Different depths see different problems. For the caption *"A red car parked beside the road"*, suppose the generator draws a flat smooth grey road, a red box with three wheels, and a scene with no clear street:

| Head | What it notices | Result |
|---|---|---|
| low (16×16) | the road has no texture, colours look flat | low score |
| mid (8×8) | the car has three wheels and an odd shape | low score |
| top (4×4) | the overall layout is not a street scene | low score |

The three scores are **added**, so a fake that fools one head can still be caught by the others. The low-level head was added because high-level features alone are not sensitive to flat, washed-out images.

**Each `DiscHead`** is a small stack of layers:

1. `1×1 Conv` reduces the features to 256 channels.
2. The **caption sentence vector** is projected, copied to every position, joined with the image features and passed through a `3×3 Conv` to give "real / fake" logits.
3. A **projection term** (dot product of image features and a projection of the caption) is large when image and caption agree.
4. The score is the average over all positions of `logits + projection`.
5. All layers use **spectral normalisation** for stable training.

**Why a frozen backbone?** The generator is small (8.3 M parameters). A strong trainable discriminator would overpower it. Frozen pretrained features give informative feedback, and only the small heads learn.

### 3.7 Losses with numbers

The discriminator scores three kinds of pairs:

| Pair | Should score |
|---|---|
| real image + **correct** caption | high (≥ +1) |
| **fake** image + caption | low (≤ −1) |
| real image + **wrong** caption | low (≤ −1) |

The third pair teaches caption matching. Wrong captions are made by shifting the captions in the batch by one position (each image receives its neighbour's caption).

**Hinge loss** (discriminator):

```
D_loss = relu(1 − real) + 0.5 × relu(1 + fake) + 0.5 × relu(1 + wrong)
```

Example with `real = 0.6`, `fake = −0.3`, `wrong = −0.9`:

```
relu(1 − 0.6)           = 0.40
0.5 × relu(1 + (−0.3))  = 0.5 × 0.70 = 0.35
0.5 × relu(1 + (−0.9))  = 0.5 × 0.10 = 0.05
D_loss                  = 0.80
```

**Generator loss:** `G_loss = − mean(score of fake images)`. The generator is rewarded when its fakes score high.

**Extra metrics logged every epoch**

| Metric | Meaning | Healthy value |
|---|---|---|
| `d_acc` | how often real > 0 and fake < 0 | around 0.5–0.7 (close to 1.0 means the discriminator is winning) |
| `match_acc` | how often a real image scores higher with its own caption than with a wrong one | as high as possible |
| `contrast` | average pixel standard deviation of an image | fake should be close to real; low fake contrast means washed-out images |

### 3.8 One training step

```
 1. Encode the captions with CLIP            → token vectors, sentence vector
 2. Make wrong captions (shift batch by 1)
 3. Generator makes fake images from noise + caption
 4. DISCRIMINATOR update  (only the 3 heads change)
        augment real and fake (translation), score the 3 pairs, hinge loss
 5. GENERATOR update × 2  (new noise each time)
 6. EMA update: smoothed copy of the generator moves slightly toward the new weights
 7. Log losses, scores, accuracies, contrast
```

The **EMA generator** (exponential moving average, decay 0.999 with warm-up) gives cleaner images than the raw weights, so **all samples and validation use it**.

---

## 4. Training settings

| Setting | Value |
|---|---|
| Image size | 128 × 128 |
| Batch size | 64 |
| Noise dimension | 128 |
| Max tokens | 32 |
| Epochs × steps | 30 × 500 (planned) |
| Optimizer | Adam, β = (0.0, 0.9) |
| Generator learning rate | 2e-4 |
| Discriminator head learning rate | 1.5e-4 |
| Generator steps per discriminator step | 2 |
| EMA decay | 0.999 |
| Text encoder | CLIP, frozen |
| Discriminator backbone | EfficientNet-B0, frozen |
| Augmentation | translation only (`use_color_aug = False`) |
| Early stop | if discriminator accuracy > 0.88 for 3 epochs |
| Speed | about 11 minutes per epoch (about 4.6 h after 25 epochs) |

**Why translation only?** DiffAugment was designed for small datasets. COCO has 118 k images and the discriminator backbone is frozen, so memorising the data is unlikely. Colour augmentation also hides the exact brightness and contrast of real photos from the discriminator, so only translation is used. It can be switched back on with `use_color_aug = True`.

---

## 5. Results

### Training log (up to epoch 26)

| Metric | Epoch 1 | Epoch 10 | Epoch 26 |
|---|---|---|---|
| Real-vs-fake accuracy (train) | 0.66 | 0.65 | 0.59 |
| Caption-match accuracy (train) | 0.85 | 0.96 | 0.96 |
| Caption-match accuracy (validation) | 0.86 | 0.89 | 0.88 |
| Image contrast: real / fake | 0.479 / 0.474 | 0.479 / 0.469 | 0.479 / 0.473 |

- The real-vs-fake accuracy stays near 0.6, which means **the generator and discriminator stay balanced**: neither one wins.
- Fake contrast stays close to real contrast, so the images are **not washed out**.
- Caption-match accuracy of about 0.96 on training and 0.88 on validation means the model can tell right captions from wrong ones.
- Validation generator loss is noisy because only 40 validation batches are used, so it is not a reliable quality signal.

### Samples during training (same 16 captions)

| Epoch 1 | Epoch 8 | Epoch 24 |
|---|---|---|
| ![](results/samples_epoch_01.png) | ![](results/samples_epoch_08.png) | ![](results/samples_epoch_24.png) |

By epoch 24 the pictures contain recognisable scenes: green fields with a cow and a horse, a red vehicle on a road with trees, a boat on water, a train on railway tracks, a blue sky with a bird, and people near a building.

### Comparison with the earlier 64×64 version

| | 64×64 (epoch 30) | 128×128 (epoch 26) |
|---|---|---|
| Real-vs-fake accuracy (train) | 0.53 | 0.59 |
| Caption-match accuracy (train / val) | 0.92 / 0.86 | 0.96 / 0.88 |
| Contrast real / fake | 0.465 / 0.458 | 0.479 / 0.473 |

The 128×128 model shows more texture and detail (grass, trees, road, water) than the 64×64 model.

> **Note:** loss and accuracy curves do not measure image quality in a GAN. The only reliable check is to look at the saved samples.

---

## 6. What went wrong first, and how it was fixed

The first version trained for 100 epochs. Samples looked best around epoch 10, then slowly turned into flat grey images, while the loss curves still looked fine.

| Problem | Evidence | Fix |
|---|---|---|
| Discriminator too strong | its accuracy rose 0.75 → 0.90 and the generator loss kept rising | frozen EfficientNet backbone, lower head learning rate, 2 generator steps per discriminator step |
| BatchNorm behaves differently in training and sampling | smooth train generator loss but jumpy validation loss; washed-out samples | instance normalisation |
| Text encoder changing during training | fixed test captions were encoded once, before the encoder changed | text encoder frozen |
| Discriminator blind to colour and contrast | flat fakes fooled it | added the 16×16 low-level head |
| Too many epochs | quality peaked early and then fell | 30 epochs, EMA weights saved every epoch, early-stop rule |
| Curves did not show the problem | grey images with normal-looking losses | added an image-contrast metric |
| Weak generator | one conv per block | two convs per block, wider channels |

Later changes: the resolution was raised from 64×64 to 128×128 (one extra up-block), and colour augmentation was switched off.

**Lesson:** always look at the samples, and save a checkpoint every epoch so the best epoch can be restored.

---

## 7. How to run it

1. Create a **Kaggle notebook** with a **GPU** and **Internet on**.
2. Add the **COCO 2017** dataset as an input. You need the folders `train2017`, `val2017` and the caption files `captions_train2017.json`, `captions_val2017.json`.
3. Set the dataset paths in the path cell. If the `annotations` folder is missing in the mounted dataset, download only the captions from the official COCO site:
   ```python
   import os, zipfile, urllib.request
   out_dir = "/kaggle/working/coco_ann"
   os.makedirs(out_dir, exist_ok=True)
   zip_path = out_dir + "/annotations_trainval2017.zip"
   urllib.request.urlretrieve(
       "http://images.cocodataset.org/annotations/annotations_trainval2017.zip", zip_path)
   with zipfile.ZipFile(zip_path) as z:
       z.extract("annotations/captions_train2017.json", out_dir)
       z.extract("annotations/captions_val2017.json", out_dir)
   ```
4. Run the notebook from top to bottom. Samples, checkpoints and per-epoch EMA generator weights are saved under `/kaggle/working/` (`samples_v5/`, `checkpoints_v5/`, `ema_weights_v5/`).
5. Training can resume from the last checkpoint if the session stops.

**Requirements:** Python 3.10, TensorFlow 2.x with Keras, `transformers` (CLIP), `numpy`, `matplotlib`, `Pillow`. EfficientNet ImageNet weights and CLIP are downloaded automatically (Internet on). Spectral normalisation uses the Keras layer, or `tensorflow-addons` if it is not available.

**If memory is a problem:** the cached images need about 6 GB of RAM. If the GPU runs out of memory, set `batch_size = 32`.

---

## 8. Generate your own images

Set your captions, load the epoch you want, and run:

```python
new_captions = ["A black cat sleeping on a red sofa",
                "A sailboat on a calm blue lake at sunset"]
images_per_caption = 4
use_epoch = 30
```

The cell then

1. loads that epoch's saved EMA generator weights,
2. encodes the captions with CLIP,
3. generates `images_per_caption` images for each caption with different random noise,
4. **sharpens** them: upscale ×2 to 256×256 with Lanczos resampling and a mild unsharp mask (radius 2, strength 80 %),
5. shows original and sharpened images side by side and saves every sharpened image as a PNG.

Sharpening makes edges look crisper but **does not add new detail**. If the sharpened result looks harsh, lower the strength to 50; above about 150 bright halos appear around objects.

---

## 9. Limitations

- **Small output size:** 128×128. Small objects and faces are blurry or distorted.
- **People and children** are often deformed (extra or merged limbs, odd faces). This is common for GANs trained from scratch on COCO.
- **Low variety per caption:** the same caption with different noise gives almost the same image (see below). The model follows the caption strongly and uses the noise very little.
- **Rare or unusual prompts** are replaced by the closest COCO-like scene.
- **Complex scenes** (many objects, text, hands) stay messy.
- The **validation generator loss is noisy**, so it is not used to judge quality.

![diversity check epoch 24](results/diversity_epoch_24.png)

*Eight images for "A dog running on green grass" with different noise: almost identical.*

---

## 10. Future work

- Increase variety with **noise injection** in the generator or a **mode-seeking loss**.
- Add a trained **super-resolution** stage (128 → 256) on higher-resolution COCO crops.
- Add a quantitative score such as **FID** or **CLIP score** on the validation captions.
- Train longer with learning-rate decay while keeping the early-stop rule.

---

## 11. Glossary

| Term | Plain meaning |
|---|---|
| **GAN** | two networks that compete: one makes images, one judges them |
| **Conditional** | the output depends on an input, here the caption |
| **Token** | a piece of text (a word or part of a word) given an ID number |
| **Vector** | a list of numbers that describes something (here 512 numbers) |
| **CLIP** | a model trained on image–text pairs; we use its text half |
| **Query / key / value** | in attention, the image asks (query), the words offer a label (key) and a content (value) |
| **Instance norm** | normalises each image's channels on their own |
| **AdaIN / style** | scale and shift per channel chosen from a conditioning vector |
| **Hinge loss** | a loss that pushes real scores above +1 and fake scores below −1 |
| **Spectral norm** | a limit on how fast a layer can change its output, for stable training |
| **EMA** | exponential moving average: a smoothed copy of the model weights |
| **DiffAugment** | augmentation applied to both real and fake images before the discriminator |
| **Mode collapse (per caption)** | the model gives almost the same image for different noise |
