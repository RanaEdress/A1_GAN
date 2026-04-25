# DSAI 490 Assignment 1: Representation Learning with Autoencoders

## Project Overview
This project implements Autoencoder (AE) and Variational Autoencoder (VAE) models for representation learning on the Medical MNIST dataset.

## Dataset
Medical MNIST dataset with six anatomical regions:
- AbdomenCT
- BreastMRI
- CXR
- ChestCT
- Hand
- HeadCT

The dataset was uploaded to Google Drive, extracted, and used after mounting Google Drive in Colab.

## Project Structure
DSAI490_AE_VAE/
- models/
  - autoencoder.py
  - vae.py
- utils/
  - data_loader.py
  - metrics.py
  - visualization.py
- training/
  - train.py
- results/
- notebooks/
- README.md
- requirements.txt

## Features
- Autoencoder for image reconstruction
- Variational Autoencoder with probabilistic latent space
- Reparameterization trick
- KL divergence loss with KL annealing
- tf.data pipeline
- Reconstruction visualization
- VAE sample generation
- Denoising experiment
- Latent space visualization using PCA
- MSE and SSIM evaluation

## Results Summary
The Autoencoder achieved better reconstruction quality, with lower MSE and higher SSIM. The VAE produced smoother reconstructions and learned a more structured latent space suitable for sample generation.

## How to Run
Install dependencies:

pip install -r requirements.txt

Run training:

python training/train.py

