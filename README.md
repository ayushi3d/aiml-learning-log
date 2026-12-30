# aiml-learning-log
# AI & Machine Learning Learning Log

**Name:** Ayushi Srivastava  
**Registration No.:** 2502190039  
**Program:** B.Tech in Mechanical & Smart Manufacturing (4th Semester)  
**Institution:** Veer Surendra Sai University of Technology (VSSUT), Burla  
**GitHub:** [github.com/ayushi3d](https://github.com/ayushi3d)  

---

## Overview

This repository documents my structured learning progression in Artificial Intelligence and Machine Learning during my 4th semester at VSSUT Burla. My preparation is organized into two sequential phases:

1. **Phase 1 — Winter Shutdown Shift (Foundational Pre-Work):** Hands-on exploration of core search algorithms, neural network decision boundaries, automatic differentiation, exploratory data analysis, and industrial visual anomaly detection across 8 structured tasks (Jobs 00–08).
2. **Phase 2 — 21-Day AI & ML Pre-Training Challenge (Current):** A daily 21-day curriculum designed to build strong mathematical, algorithmic, and numerical computing fundamentals before advancing to full-scale applied ML and smart manufacturing projects.

---

## Phase 1: Winter Shutdown Shift — Foundational Pre-Work

Prior to starting the 21-day pre-training challenge, I completed the following foundational tasks covering classical search, neural network mechanics, end-to-end data pipelines, and industrial inspection benchmarks.

### Progress Checklist

- [x] **Job 00:** GitHub profile, repository structure, and developer workspace setup
- [x] **Job 01:** 3-class image classifier (Pen, Coin, Eraser) trained via browser transfer learning on Teachable Machine
- [x] **Job 02:** Grid-based path planning comparison (Dijkstra vs. A*) in [AtsushiSakai/PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics)
- [x] **Job 03:** Graph search comparison (BFS vs. A*) on the Romania map problem (Arad to Bucharest) in [aimacode/aima-python](https://github.com/aimacode/aima-python)
- [x] **Job 04:** Non-linear Spiral dataset classification on TensorFlow Playground (Test loss: 0.093, 12 neurons)
- [x] **Job 05:** Regression fundamentals and out-of-distribution domain generalization via [microsoft/ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners)
- [x] **Job 06:** Scalar autograd engine and backpropagation fundamentals via [karpathy/micrograd](https://github.com/karpathy/micrograd)
- [x] **Job 07:** End-to-end ML workflow and exploratory data analysis (EDA) histograms via [ageron/handson-ml3](https://github.com/ageron/handson-ml3) in Google Colab
- [x] **Job 08:** Unsupervised industrial visual anomaly detection and MVTec AD benchmark exploration via [openvinotoolkit/anomalib](https://github.com/openvinotoolkit/anomalib)
- [ ] **Jobs 09 – 10:** Scheduled next

### Key Technical Takeaways (Phase 1)

- **Job 02 (Heuristic Path Planning):** A* expands significantly fewer search nodes than Dijkstra's algorithm by guiding exploration with an admissible Euclidean distance heuristic toward the target rather than expanding uniformly in all directions.
- **Job 03 (Uninformed vs. Informed Graph Search):** On the Romania routing benchmark (Arad to Bucharest), Breadth-First Search minimizes intermediate city hops (yielding a 450 km path via Fagaras), whereas A* combines actual road step costs with an admissible straight-line heuristic to find the true shortest route (418 km via Rimnicu Vilcea and Pitesti).
- **Job 04 (Neural Network Capacity & Overfitting):** Solved the non-linear Spiral classification boundary using 2 hidden layers (`7 + 5 = 12` neurons, `Tanh` activation, learning rate `0.03`), achieving a test loss of `0.093`. Observed that adding neurons beyond the geometric complexity of the boundary causes the network to memorize training noise rather than generalize.
- **Job 05 (Domain Generalization in Regression):** Distinguished input features from target variables in supervised regression and analyzed domain shift—demonstrating why a regression model trained on US pumpkin market prices cannot generalize to local Sambalpur market tomato prices without domain-specific training data.
- **Job 06 (Reverse-Mode Automatic Differentiation):** Traced how `.backward()` traverses a dynamic computation graph in reverse using the chain rule to populate gradients (`a.grad`, `b.grad`), attributing output sensitivity proportionally across upstream addition and multiplication nodes.
- **Job 07 (Exploratory Data Analysis & Data Leakage):** Executed the California Housing pipeline (Hands-On ML Chapter 2) in Google Colab, inspecting feature distributions, capped target values, and tail-heavy histograms while separating valid predictive features from potential data leakage.
- **Job 08 (Industrial Defect Detection):** Explored unsupervised visual anomaly detection on the MVTec AD dataset (`screw`, `metal_nut`, `grid`), understanding why manufacturing QA models train exclusively on defect-free samples to detect unseen surface flaws, alongside comparing Apache-2.0 software licensing with non-commercial research dataset terms.

---

## Phase 2: 21-Day AI & ML Pre-Training Challenge

Building on the Winter Shutdown Shift, I am currently completing a structured **21-day AI & ML Pre-Training program** focused on core algorithms, statistical intuition, from-scratch Python implementations, and vectorized numerical computing.

**Current Status:** Day 7 / 21 Completed

### Detailed Daily Log & Resources (Days 1–7)

| Day | Repository / Resource | Core Focus & Technical Takeaways |
| :--- | :--- | :--- |
| **Day 1** | [microsoft/ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) | Reviewed the core machine learning lifecycle, data preparation workflows, and the distinction between classical inferential statistics (hypothesis testing and explanation) and machine learning (predictive generalization on high-dimensional data). |
| **Day 2** | [googlecreativelab/teachablemachine-community](https://github.com/googlecreativelab/teachablemachine-community) | Built and stress-tested a 2-class browser image classifier using TensorFlow.js transfer learning. Analyzed how background shadows, hand posture, and out-of-distribution objects cause closed-set classification errors when a dedicated background class is absent. |
| **Day 3** | [afshinea/stanford-cs-229-machine-learning](https://github.com/afshinea/stanford-cs-229-machine-learning) | Studied Stanford CS 229 reference sheets covering supervised/unsupervised learning, regularization, and bias-variance tradeoffs. Mapped underfitting (high bias) and overfitting (high variance) to mechanical workshop tolerances and fixture design. |
| **Day 4** | [scikit-learn/scikit-learn](https://github.com/scikit-learn/scikit-learn) | Explored the unified estimator API (`model.fit(X, y)` and `model.predict(X_new)`) and studied the example gallery, focusing on *"A demo of structured Ward hierarchical clustering on an image of coins"* to see how spatial connectivity constraints segment image pixels into distinct objects. |
| **Day 5** | [trekhleb/homemade-machine-learning](https://github.com/trekhleb/homemade-machine-learning) | Examined from-scratch Python implementations of core algorithms, specifically polynomial feature mapping in non-linear logistic regression for microchip quality-control boundaries. Contrasted scratch coding (essential for mathematical intuition) with optimized production libraries (required for factory reliability and speed). |
| **Day 6** | [rougier/numpy-100](https://github.com/rougier/numpy-100) | Completed Exercises #1–#10 in Google Colab, practicing array memory byte inspection (`nbytes`), zero-copy strided slicing (`[::-1]`), matrix reshaping (`reshape`), and flat non-zero index extraction (`nonzero` / `flatnonzero`). |
| **Day 7** | [dair-ai/ML-YouTube-Courses](https://github.com/dair-ai/ML-YouTube-Courses) | Curated university lecture series for deeper theoretical study alongside hands-on coding, and consolidated the first week's progress and starred repositories into this structured learning log. |

---

## Learning Objectives

- **Mathematical & Algorithmic Fluency:** Build clear intuition for optimization, loss functions, regularization, and model evaluation beyond high-level API calls.
- **Scientific Python & Data Handling:** Strengthen fluency in NumPy, Pandas, Matplotlib, and scikit-learn for clean data preprocessing and experimentation.
- **From-Scratch to Production:** Understand internal mechanics by reading and writing foundational implementations before scaling with frameworks like PyTorch and ONNX.
- **Applied Engineering Integration:** Connect machine learning and computer vision workflows directly to mechanical engineering, robotics, CAD/CAM, and automated quality inspection.
- **Consistent Documentation:** Maintain clear, reproducible technical notes and version-controlled progress across all 21 days of training.

---

*This repository is updated daily as I progress through Days 8–21 of the AI & ML Pre-Training Challenge.*
