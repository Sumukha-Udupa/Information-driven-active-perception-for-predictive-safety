
# Information-Driven Active Perception for k-step Predictive Safety Monitoring

This repository contains the official code implementation for the paper: **"Information-Driven Active Perception for k-step Predictive Safety Monitoring"**.

## Overview

Runtime verification and predictive monitoring are essential for ensuring the safety of autonomous systems. This codebase implements a novel active perception policy for predictive safety monitoring in partially observable stochastic systems under strict sensing and communication budgets. 

By utilizing observable operators, this framework bypasses the exponential state-space explosion typically associated with POMDPs, allowing for efficient, scalable computation of the k-step Shannon conditional entropy of future safety states.

### Usage:
* To run the examples in the paper, use the script_for_running_predictive_safety.py. 
* You may change the paramerters in this file or make changes to the environment in the other files in the Example folder.
* If you find this repo useful, please cite our paper.