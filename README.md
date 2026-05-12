# Sinabs-based SCNN Training, Testing, and SynOps Evaluation

This repository provides Python scripts for training and testing a Spiking Convolutional Neural Network (SCNN) using the [Sinabs](https://sinabs.readthedocs.io/) library.  
In addition to standard classification evaluation, this repository also estimates the average inference computational cost of the trained model on a given dataset using the SynOps calculation method.

## Overview

The main purpose of this repository is to provide a complete workflow for:

1. Loading event-based tactile data.
2. Training an SCNN model with Sinabs.
3. Testing the trained SCNN model on a target dataset.
4. Computing classification metrics such as accuracy, precision, recall, F1-score, and confusion matrix.
5. Estimating the average inference cost of the trained model using SynOps.

The SynOps measurement is used to approximate the number of synaptic operations required during inference. This provides a hardware-relevant estimate of the computational cost of an SNN model, especially for event-driven or neuromorphic implementations.
