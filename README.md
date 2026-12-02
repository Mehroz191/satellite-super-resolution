# Satellite image super-resolution (4x)

Turn a small, blurry aerial image into one 4 times bigger and sharper. I trained two neural networks from scratch in PyTorch, SRCNN and EDSR, on the UC Merced aerial dataset, compared them with ordinary bicubic resizing, and put the better one online as a Streamlit app.

Live demo: [satellite-sr-mehroz.streamlit.app](https://satellite-sr-mehroz.streamlit.app/)

![Comparison of input, bicubic, SRCNN, EDSR and the original](results/comparison.png)

## Results

Test set of 210 images (10 from each of the 21 land-use classes), never used during training. Each 256 x 256 image is shrunk to 64 x 64 and enlarged back by 4x.

| Method | PSNR (dB) | SSIM | Gain over bicubic |
|---|---|---|---|
| Bicubic resizing | 25.60 | 0.6975 | |
| SRCNN | 26.74 | 0.7463 | +1.14 dB |
| EDSR (used in the app) | 27.56 | 0.7750 | +1.96 dB |

PSNR and SSIM are computed on full RGB images. Many papers report PSNR on the luminance channel with the borders cropped, so these numbers are not directly comparable with published tables.

The gain depends a lot on what is in the image:

![PSNR gain over bicubic for each land-use class](results/per_class_gain.png)

EDSR helps most on runways (+3.66 dB), harbours (+2.85), airplanes (+2.79) and buildings (+2.72). These have straight edges and repeating shapes that the model can predict. It helps least on agricultural fields (+0.66), rivers (+0.77) and forests (+0.78), where the fine texture is random and is simply not present in a 64 x 64 image.

## How it works

1. Data: the [UC Merced Land Use dataset](https://huggingface.co/datasets/blanchon/UC_Merced), 2,100 aerial images of US urban areas at 0.3 m per pixel, 256 x 256, in 21 classes. Split per class into 1,680 training, 210 validation and 210 test images with a fixed seed.
2. Training pairs: each sharp image is shrunk 4x with bicubic resizing. The model sees the small version and learns to reproduce the sharp one.
3. Training: random 96 x 96 crops, random rotations and flips, L1 loss, Adam with a cosine learning-rate schedule, on a free Google Colab T4 GPU. The model with the best validation PSNR is kept.

The two models:

| | SRCNN (2014) | EDSR (2017) |
|---|---|---|
| Input | the bicubic-enlarged image (256 x 256) | the small image (64 x 64) |
| Size | 3 convolution layers, 69,251 parameters | 16 residual blocks, 1,517,571 parameters |
| Upscaling | done beforehand by bicubic | learned, with two pixel-shuffle x2 layers |
| Training | 20,000 steps, learning rate 3e-4 | 30,000 steps, learning rate 2e-4, about 17 minutes |

My EDSR adds a bicubic shortcut: the network predicts only the difference between the bicubic image and the sharp image. This makes training start from bicubic quality instead of from nothing.

![Validation PSNR during training](results/training_curves.png)

SRCNN starts below bicubic and levels off around 26.6 dB on the validation set. EDSR is above bicubic from the first check and levels off around step 25,000.

## The app

![Screenshot of the Streamlit app](results/app_screenshot.png)

- Try an example: test images the model has never seen. The app shrinks the image, enlarges it with bicubic and with EDSR, and shows the PSNR of both against the original.
- Upload your own: enlarges your image 4x. Tick the test-mode box if your image is already sharp, and the app scores both methods against it.

The app runs on Streamlit Community Cloud's free tier. If nobody has used it for a while it goes to sleep, and the first visitor has to wait about half a minute for it to wake up.

## Background: why I rebuilt this project

My first version of this project was based on an existing open-source SRCNN implementation, with a Streamlit interface I added. The training code in it had bugs that stopped it from running, so the weights it used were not trained by me, and it reported "accuracy", which doesn't mean anything for image reconstruction. I rebuilt everything from scratch: data pipeline, both models, training, proper evaluation with PSNR and SSIM on a held-out test set, and a new app that uses my own model.

## Limitations

- The low-resolution images are made by bicubic shrinking. Real low-resolution satellite images also have blur, sensor noise and compression, so results on real images will be weaker than the test numbers suggest.
- UC Merced is aerial imagery of US cities. Other regions, seasons and sensors may need more training data.
- Training with L1 loss gives safe, slightly smooth results. Fine textures like roof tiles and leaves are not recovered.

## Future work

- Train with realistic degradations (blur, noise, JPEG) so the model works better on real low-resolution images
- Try a perceptual or GAN loss (as in ESRGAN) for sharper textures, and compare honestly against PSNR
- Try a transformer-based model such as SwinIR
- Train on real pairs of low- and high-resolution satellite images

## Run it yourself

```
pip install -r requirements.txt
streamlit run app.py
```

To retrain the models, open `satellite_sr.ipynb` in Google Colab with a GPU runtime and run the cells in order.

## Project structure

```
├── app.py               Streamlit app
├── model.py             EDSR model
├── edsr.pt              trained EDSR weights
├── requirements.txt
├── satellite_sr.ipynb   data, training and evaluation (Google Colab)
├── examples/            test-set images used in the app
└── results/             figures and test scores
```

## Author

Mehroz, Department of Electrical Engineering, University of Engineering and Technology, Peshawar

- GitHub: [Mehroz191](https://github.com/Mehroz191)
- LinkedIn: [linkedin.com/in/mehroz-khan-77341a167](https://www.linkedin.com/in/mehroz-khan-77341a167)
- Email: mehrozkhan473@gmail.com
