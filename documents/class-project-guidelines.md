# Class project guidelines

*6.7920* *Reinforcement Learning: Foundations and Methods, Fall 2026*

As part of the requirements of the course, you are to carry out a project on a topic of your choice, related to the subject of this class. 

**Important dates:**

- Friday 10/30 (11:59pm ET): Project proposal due, but preferably earlier
- Sunday 12/6: Project presentations due (this is a hard deadline, no late days permitted)
- Tuesday 12/8 and Thursday 12/10: Project presentations, details to be announced
- No final report due

## Project Description

The project entails your choosing a topic, writing a project report, and making a short presentation during the last week of classes. You are expected to submit a 1-page project proposal. You are encouraged to talk to the instructor before then, about the topic you have in mind.

There are two types of projects:

1. **(Theoretical project)** Read, report, and extend on 2-3 theoretical papers in the area. This involves understanding deeply and evaluating critically the papers. Beyond a synthesis of the material you read, you would be expected to offer your own thoughts on possible directions for further research, possible extensions, etc.
2. **(Computational project)** Pick a particular problem of interest, formulate a reinforcement learning problem, and implement one or more computational approaches to solve it. You may focus on the problem itself (that is, compute solutions for variants of the problem and develop some insights), or on an assessment of computational methods (try different algorithms, and compare their performance).

These could also be a mini-research project related to your areas of interest. **Either way, you must apply or extend a healthy dose of concepts from the course.**

**Groups**: For a project of type (1) you are required to work alone. For a project of type (2) you can work alone or in a group of 2 people.

**Scope**: Scope the project to be about a month's worth of work.

**Our recommendation**: Most students will benefit the most from computational projects. These present the opportunity to translate what you have learned into something tangible, and also give the satisfaction of seeing something work (or first fail, and then work).

## Relation with thesis work

Class projects must be distinct from thesis work. That is, an activity that is part of ongoing thesis-related research is not appropriate. On the other hand, if your class project happens to generate interesting directions or ideas, you are free to *subsequently* incorporate them in your thesis or a research paper. 

For undergrads, the project should be distinct from any UROP projects you’re involved in.

## More guidance on computational projects

In an computational project, you can work with the mindset of either an “engineer” or a “scientist.” Let us explain.

1. As an **engineer**, you pick a problem that interests you (e.g., a robotics task, financial portfolio optimization, a certain type of inventory control or revenue management, etc. etc.), formulate the problem, and then start experimenting. You can explore, for example, with different training/algorithms, different choices of parameters within a class of algorithms, different approximation architectures, different exploration methods, etc.
    - It is advisable to first experiment with easy (e.g., low-dimensional) versions of your problem, on which you might be able to compare with exact solutions. When moving to harder instances, it helps to have a few benchmark instances on which you will be comparing different methods. It can also be helpful to have a simple heuristic or a simple method that functions as a baseline or strawman that you want to beat.
    - The ideal result would be a demonstration that a certain type of method works well on your problem. However, negative results, showing that certain methods fail, together with an explanation of why they fail, are also useful.
2. As a **scientist** you may be less interested in solving a specific type of problem, but rather you aim to compare different methods and understand their empirical properties. In this mode, you start with a scientific question (e.g., “when is TD(1) preferable to TD(0)” or “how is the convergence rate and performance affected by certain choices”). You can pick some benchmark problems for which the results will be easy to interpret or visualize, and then carry out a systematic set of experiments. Note that the standard practice in the scientific method is to formulate some hypotheses before you start your experimentation.

### Rules of thumb

- The most satisfying projects we have seen are ones that isolate a small part of a bigger problem and does a good combination of modeling, applying RL methods, and analyzing and interpreting the results. For example, suppose your ultimate goal is to advance RL for LLMs. I suggest identifying a specific challenge to focus on, perhaps that rewards are stochastic or biased. Then, one can select a suitable benchmark (perhaps unrelated to LLMs) or create a simple one that exhibits this problem, and use it as a testbed for designing and evaluating a solution.
- Focus on insight rather than raw performance — what did the experiments tell you about the algorithm or the problem?
- Explain how you model and formulate the problem as a RL problem.
- Don't spend the month building the environment and run out of time to do computational experiments.
- Don't use RL to solve what is fundamentally a supervised learning problem. (A common pitfall: using RL for trajectory optimization from images, when simply identifying the trajectory from vision and tracking it with a classical controller like LQR would suffice.) Use RL only if decision-making under uncertainty or long-term credit assignment is central to the task.
- Use at least one simple baseline (e.g., random policy, heuristic policy, or supervised imitation baseline) for comparison, which helps you see if a RL method is working.
- Reflect on what didn’t work and how you’d extend or improve it (limitations and future work).
- You don't need successful results to get a good grade, but the results should be explained.

### Software

You are free to use existing software and packages. Your time is better spent on running interesting experiments and thinking about useful modifications, rather than coding.

A typical computational project will involve two main modules: (i) a model or simulator that generates training data, and on which you can test final performance, and (ii) a training/learning algorithm (or family of algorithms). For the simulator, you may need to build it yourself. For the training algorithms, you are free to use whatever existing implementations you can find, although it will be generally preferable if you have the latitude to modify the code in order to try various choices.

Some software resources and packages that are available are:

- [Gymnasium](https://gymnasium.farama.org/index.html) (formerly OpenAI gym), is a popular RL toolkit with many benchmark environment and algorithms. You can follow their interface when developing your own simulator, as it will make integrating it with most popular RL algorithms easier.
- [stable baselines](https://stable-baselines.readthedocs.io/en/master/), which provides many stable implementations of popular algorithms.
- CleanRL provides good one-file implementation of popular algorithms
- This [tutorial](https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html) shows an example of how to use PyTorch to train a Deep Q Learning (DQN) agent on the CartPole-v0 task from the OpenAI Gym.
- [RLlib](https://docs.ray.io/en/latest/rllib/index.html), which is an open-source library for reinforcement learning (RL), offering support for production-level, highly distributed RL workloads.

## More guidance on theoretical projects

- Theoretical projects would be appropriate if you are prepared to meet a high bar: simply understanding and summarizing the papers would not be enough; some original thoughts will be expected.
- Applying RL to a theoretical subject like mathematics does not make it a theoretical project. A theoretical project should focus on the theory of RL / DP.

## Milestones

1. Proposals are to be submitted via Gradescope.
2. Short presentations (no more than 10 min + a few minutes for questions) will take place during one of several extended class sessions (some of which may run in parallel). We encourage all students to attend if you can, and to celebrate together all we have learned this semester. *The final timing will be announced later, depending on the number of groups.*
3. Your presentation slides (if any) should be made available to the teaching staff, via Gradescope, by the start of the presentations on Thursday Dec 4.
4. A final version of the report should be submitted via Gradescope.

### Project proposal format

**Length**: 1 page

Project proposals will be graded for completion. We invite you to come to office hours to discuss (instructors and TAs are all happy to discuss projects).

That said, here is a suggested structure of what to include in your project proposal, both for your own sake and for discussion with course staff:

- Challenge
- Problem
- Modeling and formulation
- Proposed approach

### Report format

**Your main report should be no more than 5 pages in length**, excluding references. Some key elements here (adapted according to your subject) would be problem statement, mathematical formulation (in good notation!), hypotheses, methods, results, conclusions. We value conciseness, focused writing, and crisp messages. Think of the style of *Nature* articles as an example.

You are free—but not expected or required—to write more, to provide explanations, show figures, or give proofs, in an appendix (10 more pages, maximum, including figures). References do not count towards any of the page counts.

## General resources

As a general resource you can check for topics and references in:

- Your textbooks:
    - Dynamic Programming and Optimal Control, by Bertsekas (including Vol 2)
    - Neuro-Dynamic Programming, by Bertsekas and Tsitsiklis
- Additional books:
    - Reinforcement Learning, by Sutton and Barto
    - Algorithms for Reinforcement Learning, by Csaba Szepesvári
- Tutorials on deep reinforcement learning
    - [https://www.microsoft.com/en-us/research/uploads/prod/2019/11/2019-12-09-Hofmann-NeurIPS-tutorial_no-video.pdf](https://www.microsoft.com/en-us/research/uploads/prod/2019/11/2019-12-09-Hofmann-NeurIPS-tutorial_no-video.pdf)
    - [https://sites.google.com/view/deep-rl-bootcamp/lectures](https://sites.google.com/view/deep-rl-bootcamp/lectures)
    - [http://icml.cc/2016/tutorials/deep_rl_tutorial.pdf](http://icml.cc/2016/tutorials/deep_rl_tutorial.pdf)
    

These guidelines are adapted from 6.231.