# PM2.5 and PM10 Prediction from Night-Time Images

A deep learning project for estimating PM2.5 and PM10 concentrations from night-time images using a fine-tuned ResNet-18 regression model.

## Project Overview

Air-quality monitoring stations provide accurate measurements of particulate matter, but they require physical sensors and fixed monitoring locations.

This project explores a computer-vision-based approach where night-time images are used to estimate:

- PM2.5 concentration
- PM10 concentration

The model is trained using images paired with particulate-matter measurements obtained from air-quality sensors.

## Dataset

The dataset contains 1,670+ night-time images.

Each image is associated with PM2.5 and PM10 values obtained from air-quality sensor measurements.

Example filename:

```text
2026-Apr-28_19_52_37@32.82@74.6.jpg