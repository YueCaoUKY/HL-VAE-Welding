# HL-VAE: Hybrid Latent Variational Autoencoder for Predictive Welding Control

This repository contains the core codebase for the **Hybrid Latent Variational Autoencoder (HL-VAE)** and its temporal modeling components, developed as part of the paper:

> **"Human Predictive Control of Welding Robot through Generative AI Enhanced Human-Robot Collaboration"**  
> Submitted to IEEE Robotics and Automation Letters (RA-L), 2026 (Under Review)

## 🔧 Overview

**HL-VAE** is a generative deep learning framework designed to model the spatiotemporal evolution of weld pool images for predictive human-robot collaboration (HRC) in robotic arc welding. By disentangling **structural** and **stochastic** information in a hybrid latent space, HL-VAE enables more accurate, interpretable, and real-time weld pool predictions.

This framework supports the **human-in-the-loop predictive control** by showing both feedback and *near-future visual predictions* to the operator via a VR interface.

## ✨ Key Features

- **Hybrid Latent Design**: Separates the latent space into structural and stochastic components for improved interpretability and fidelity.
- **Temporal Modeling**: Integrates LSTM-based latent dynamics for 5-second horizon weld pool prediction.
- **Real-Time Capability**: Generates predictive views at 10 Hz, enabling immersive and responsive feedback in a Unity-based VR interface.
- **Unity Integration**: Includes a demo video showcasing deployment within a virtual welding environment.


## 📽️ Demo

The following demo videos are included in this repository to illustrate the deployment and validation of HL-VAE:

- **DemoVideo.mp4**: Deployment of the HL-VAE model in a VR-based human-robot collaboration setup. The generative model predicts near-future weld pool views to assist human operators in proactive control.
- **experimental_validation.mp4**: Frame-by-frame reconstruction of real experimental weld pool images using the HL-VAE, demonstrating its fidelity in recovering physical observations.
- **simulation.mp4**: Pure simulation of weld pool evolution driven only by simulated welding speed commands, showing the predictive capability of HL-VAE without real images.

## 🔒 License

This project is released for academic use. See `LICENSE` for details.

## 📬 Contact

For questions or collaboration requests, please contact:  
**Yue Cao** (University of Kentucky) – yca247@uky.edu


---

**Note**: The codebase will be **continuously updated and refined** for improved clarity and usability.  
The associated dataset will be made available **upon acceptance** of the manuscript.
