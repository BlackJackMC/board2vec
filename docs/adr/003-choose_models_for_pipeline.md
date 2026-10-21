# 003. Choose PSENet, CLIP, InkSight, and DeepSketch for pipelines

**Date**: 22/10/2026
**Status**: Drafted/**Under review**/Accepted

## Context
There are 4 tasks we need to complete:
- Identify all region with either sketch or handwriting 
- Classify all identified region
- Convert handwriting region to svg
- Convert sketch region to svg

## Decision
Here are the chosen model for each task. Explanation will follow:
- Identify all region with either sketch or handwriting: Fine-tuned PSENet
- Classify all identified region: CLIP
- Convert handwriting region to svg: InkSight
- Convert sketch region to svg: DeepSketch

### Identify all region with either sketch or handwriting
Since we cannot find any model that support both scene text detection and hand-drawn sketches or diagrams detection, we follow the [Automated Whiteboard Lecture Video Summarization by Content Region Detection and Representation](https://sci-hub.reatk.com/10.1109/icpr48806.2021.9412386) method by fine-tuning a scene text detection model with UNet-like structure to detect sketches.

### Classify all identified region
To keep up with the tightly constrained time frame, we choose zero shot method to avoid training time.

### Convert handwriting region to svg
They claim to be the SOTA, so we give them the benefit of the doubt.

### Convert sketch region to svg
InkSight has many limitations when working with sketches. So we find another model specializing in sketch vectorization.

## Trade-offs
We do not know.