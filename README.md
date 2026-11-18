# Invented Speech: An Experiment in Emergent Acoustic Communication Between Agents

*Myles Barney, BYU CS401R Fall 2026*

### Project Introduction

We propose an experiment which investigates emergent communication between agents through a continuous acoustic channel. We train two agents, a speaker and a listener. The speaker sees a target object and the listener sees four candidate objects and must identify the speaker's target object. The speaker must produce a short sound using a simple formant synthesizer and communicate the correct object to the listener. We ask the question: can agents learn to communicate meaning through sound and what structure emerges in their signals? We find this question compelling because it provides a controlled setting where we can study how sounds acquire meaning, whether reusable communication patterns emerge without a predefined vocabulary, and how agents solve complex linguistic tasks when provided with limited capabilities. 

## Research Log

### 11.16.26
Initialized project and implemented first iteration of REINFORCE training for Speaker and Listener agents. Trained first agents. 

Following evaluation, we found that the trained speaker and listener were able to achieve near perfect communication for objects in training, but on held out combinations the performance never improved during training. This indicated a need to adjust training parameters.
![training and evaluation curves](img/split.png)

### 11.18.26

Made changes to REINFORCE hyperparameters to encourage exploration. The changes weren't sufficient to push the speaker to create a generalizable language.