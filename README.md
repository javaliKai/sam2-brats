# Zero-Shot 3D Brain Tumor Segmentation with SAM2

Code and experiment artifacts for the journal project:

**“Zero-Shot 3D Brain Tumor Segmentation: Evaluating SAM2 across Multimodal Brain MRI”**

---

## Methodology

![Methodology](assets/methodology.png)

---

## Overview

This project explores whether **SAM2**, a foundation model originally designed for promptable segmentation and video object tracking, can be adapted for **zero-shot 3D brain tumor segmentation** on **multimodal brain MRI**.

The main idea is to investigate how a strong 2D/video segmentation model behaves when applied to a 3D medical imaging setting, especially when no task-specific retraining is performed.

---

## Goal of the project

The goal of this work is to evaluate:

- whether SAM2 can produce meaningful tumor segmentation in a zero-shot setting
- how different **prompt strategies** affect segmentation quality
- how segmentation can be propagated across MRI slices as a sequence
- the practical strengths and limitations of using a general-purpose vision foundation model for medical imaging

This repository is intended to document the **experimental workflow** used in the study rather than provide a polished production pipeline.

---

## What this repository contains

This repo contains the code used to run the experiments for the paper, including:

- MRI slice preparation and sequence construction
- prompt-based SAM2 inference workflow
- explored prompt strategies
- segmentation generation across slices / frames
- result visualization used during analysis

---

## Prompt strategies explored

The study investigates multiple prompt settings to understand how prompt design affects zero-shot tumor segmentation performance.

![Prompt Strategies](assets/prompt.png)

---

## Example segmentation result

Below is an example showing segmentation propagated across frames / slices for one sample.

![Segmentation Result](assets/segmentation.png)

This illustrates the core idea of the project: treating a 3D MRI volume as a sequential structure and observing how SAM2 responds to different prompting conditions across the volume.

---

## Research intention

This project is not meant to claim that SAM2 is a direct replacement for dedicated medical segmentation models.  
Instead, it asks a more practical research question:

> How far can a strong promptable segmentation model go in zero-shot brain tumor segmentation before task-specific adaptation becomes necessary?

By studying this, the project helps clarify both the **potential** and the **limitations** of foundation models in medical image segmentation.

---

## Repository note

This repository is shared mainly as a **research artifact** and **code reference** for the paper.

Because the experiment was developed in a tightly coupled lab setup, the code is **not fully plug-and-play**. Reproducing the full pipeline may be difficult without adapting:

- dataset paths and local directory structure
- model checkpoints and environment configuration
- preprocessing assumptions
- lab-specific runtime dependencies

For that reason, this repo should be viewed as:

- a reference for the experiment logic
- a record of the implementation used in the study
- a portfolio / research demonstration of the workflow

rather than a one-click reproduction package.

---

## Paper

This work is featured in the following journal paper:

**Zero-Shot 3D Brain Tumor Segmentation: Evaluating SAM2 across Multimodal Brain MRI**  
DOI: [10.22214/ijraset.2026.77569](https://doi.org/10.22214/ijraset.2026.77569)

![Paper Screenshot](assets/paper.png)

---

## Why this project matters

Foundation models such as SAM2 have shown impressive generalization in natural images and videos, but medical imaging poses a very different challenge. Brain tumor MRI involves:

- subtle boundaries
- multimodal inputs
- highly domain-specific visual patterns
- volumetric consistency across slices

This project provides a focused case study on how a modern segmentation foundation model behaves under those constraints in a zero-shot setting.

---

## Scope of this repository

This repository is best suited for people who want to:

- understand the experimental direction of the paper
- inspect the inference and prompting workflow
- review how SAM2 was tested in a 3D brain MRI context
- use the code as a reference for related research ideas

It is less suited for users expecting a clean end-to-end package for immediate reproduction.

---

## Summary

In short, this project is a research-driven exploration of using **SAM2 for zero-shot 3D brain tumor segmentation** by framing MRI slices as a sequential segmentation problem and evaluating how different prompts influence the result across multimodal brain MRI.
