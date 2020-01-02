Ideas for Google Summer of Code 2020
====================================

These are a list of ideas compiled by mlpack developers; they range from simpler code maintenance tasks to difficult machine learning algorithm implementation, which means that there are suitable ideas for a wide range of student abilities and interests.  The "necessary knowledge" sections can often be replaced with "willing to learn" for the easier projects, and for some of the more difficult problems, a full understanding of the description statement and some coding knowledge is sufficient.

In addition, these are not all of the possible projects which could be undertaken; new, interesting ideas are also suitable.

A list of projects from 2013, 2014, 2015, 2016, 2017, 2018 and 2019 that aren't really applicable to this year, can be found [here](https://github.com/mlpack/mlpack/wiki/OldSummerOfCodeIdeas).

For more information on any of these projects, visit #mlpack in freenode (IRC) or email  mlpack@lists.mlpack.org (see also http://knife.lugatgt.org/cgi-bin/mailman/listinfo/mlpack).  It is probably worth consulting the mailing list archives first; many of these projects have been discussed extensively in previous years.  **Also, it is probably not a great idea to contact mentors directly (this is why their emails are not given here); a public discussion on the mailing list is preferred, if you need help or more information. Please also do not expect the mentors to respond to individual emails for this very reason.**

***If you are looking for how to get started with mlpack***, see the [GSoC](http://www.mlpack.org/gsoc.html) page, the [community](https://www.mlpack.org/community.html) page, and the [tutorials](https://www.mlpack.org/doc/mlpack-git/cli_documentation.html#tutorials) and try to compile and run simple mlpack programs.  Then, you could look at the list of issues on Github and maybe you can find an easy and interesting bug to solve.

For an application template, see the [Application Guide](https://github.com/mlpack/mlpack/wiki/Google-Summer-of-Code-Application-Guide).

 * [NeuroEvolution of Augmenting Topologies](#neuroevolution-of-augmenting-topologies)
 * [Particle swarm optimization](#particle-swarm-optimization)
 * [mlpack-TensorFlow translator](#mlpack-tensorflow-translator)
 * [mlpack on RPi and other resource constrained devices](#mlpack-on-rpi-and-other-resource-constrained-devices)
 * [Reinforcement learning](#reinforcement-learning)
 * [Algorithm optimization](#algorithm-optimization)
 * [String processing utilities](#string-processing-utilities)
 * [Automatic bindings to new languages](#automatic-bindings-to-new-languages)
 * [Improvement of tree traversers](#improvement-of-tree-traversers)
 * [Essential Deep Learning Modules](#essential-deep-learning-modules)
 * [Profiling for parallelization](#profiling-for-parallelization)
 * [Application of ANN Algorithms Implemented in mlpack](#application-of-ann-algorithms-implemented-in-mlpack)
 * [Quantum Gaussian Mixture Models](#quantum-gaussian-mixture-models)

NeuroEvolution of Augmenting Topologies
--------------------

Neuroevolution is a form of reinforcement learning, meaning that incoming data is raw and not marked or labeled. Instead, specific actions are rewarded or discouraged.

<p align="center">
<img src="https://kurg.org/media/mario_cart.gif" alt="mario cart"> <img src="https://kurg.org/media/mario_world.gif" alt="mario world">
</p>
<p align="center">
<sup>Mario Kart 64 by Nick Nelson and MarI/O by Seth Bling</sup>
</p>

NeuroEvolution of Augmenting Topologies (NEAT) can evolve networks of unbounded complexity from a minimal starting point, by searching the search space of simple networks and then looks at increasingly complex networks, which is called complexification [[Stanley]](http://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf).

There are many use cases for neuroevolution; NEAT has been used in many fields, from physics calculations to game development [Miikkulainen]. Researchers at Fermilab used NEAT to compute the most accurate current measurement of the mass of the top quark at the Tevatron Collider. On the other end of the spectrum, NEAT was used in the MarI/O project written by Seth Bling, who was able to complete the first level of Super Mario World using NEAT [[Bling]](https://www.youtube.com/watch?v=qv6UVOQ0F44).

NEAT must be implemented according to mlpack's optimization interface so that the method can work with different functions.

**difficulty:** 8/10

**deliverable:** Implemented NeuroEvolution of Augmenting Topologies (NEAT) and proof (via tests) that the algortihms works on different test functions.


**necessary knowledge:** a working knowledge of what neural networks are, willingness to dive into some literature on the topic, basic C++

**recommendations for preparing an application:** To be able to work on this you should be familiar with the source code of mlpack and mlpack's optimization framewwork ensmallen. We suggest that everyone who wishes to apply for this idea, try to compile the source code and explore the source code.

**relevant tickets:** none are open at this time

references: [Evolving Neural Networks through Augmenting Topologies](http://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf), [ensmallen: a flexible C++ library for efficient function optimization](https://www.ensmallen.org/files/ensmallen_2018.pdf)

**potential mentor(s):** Marcus Edel

Particle swarm optimization
--------------------

Particle swarm optimization (PSO) is a population-based stochastic optimization technique developed by Eberhart and Kennedy in 1995, inspired by social behavior of bird flocking or fish schooling;

<p align="center">
<img src="http://kurg.org/media/pso_illustration.jpg" width="400" alt="PSO Illustration">
</p>
<p align="center">
<sup>Walter Baxter - A murmuration of starlings at Gretna.</sup>
</p>

In PSO, the potential solutions, called particles, fly through the problem space by following the current optimum particles to find a solution. Several variants of PSO have been proposed up to date e.g.

- **global best (gbest) PSO**: uses a star neighborhood topology, where each particle has the entire swarm as its neighborhood (all particles are attracted to one global best position).

- **local best (lbest) PSO**: uses a ring topology, where each particle’s neighborhood consists of itself and its immediate two neighbors (each particle is attracted to a different neighborhood position).

In recent years, Particle Swarm Optimization (PSO) methods have gained popularity in solving single objective but solving constrained optimization problems using PSO has been attempted in past but arguably stays as one of the challenging issues. For unconstrained problems we have something like this:

```c++
class ObjectiveFunction
{
  // Evaluates the actual optimization problem.
  double Evaluate(...)
}

ObjectiveFunction f;
Optimizer optimizer(....);
optimizer.Optimize(f, f.GetInitialPoint());
```

This idea takes a closer look at [constrained optimization problems](https://en.wikipedia.org/wiki/Test_functions_for_optimization#Test_functions_for_constrained_optimization) that are encountered in numerous applications (using PSO).

So this project is divided into two parts: First implement one or two unconstrained methods and afterwards takes a look at one or two constrained methods. Note mlpack has already an optimization infrastructure for handling [unconstrained](https://github.com/mlpack/ensmallen/tree/master/include/ensmallen_bits) [problems](https://github.com/mlpack/ensmallen/tree/master/include/ensmallen_bits/problems), However, there is no infrastructure to deal with constrained problems. That is a detail that will need to be worked out in the proposal. For constrained PSO, we wish to pass a number of constraints, I can imagine an API something like this:

```c++
class ConstrainedFunction
{
  // Evaluates the actual optimization problem.
  double Evaluate(...) {}

  // Returns all equality constraints of the given problem.
  // Maybe it makes sense to express the constraineds in a matrix form or
  // perhaps we can use C++11 lambda functions, maybe a combination of both.
  void EqualityConstraint(...) {}
}
```

Note that this is just an idea---there are many details left to be figured out.

**difficulty:** 7/10

**deliverable:** working PSO optimizer for unconstrained and contrained problems.

**necessary knowledge:** basic data science concepts, good familiarity with C++ and template metaprogramming (since that will probably be necessary), familiarity with mlpack optimizer API (see [https://github.com/mlpack/ensmallen/tree/master/include/ensmallen_bits/problems](https://github.com/mlpack/ensmallen/tree/master/include/ensmallen_bits/))

**relevant tickets:** none are open at this time

**potential mentor(s):** Marcus Edel

**recommendations for preparing an application:** This project can't really be designed on-the-fly, so a good proposal will have already gone through the existing codebase and identified what parts of the API will need to change (if any).

mlpack-TensorFlow Translator
----------------------------

<p align="center">
<img src="http://ratml.org/misc_img/mlpack_translation.png" width="600" alt="mlpack translation to other libraries">
</p>

mlpack has a neural network module in `src/mlpack/methods/ann/`, which is made up of roughly the same components as all of the other toolkits, like TensorFlow, Keras, MXNet, PyTorch, DyNet, and others.  When each of these libraries save neural networks, they are just saving the weights and the structure of the network.  So, it **should** be possible to take a model trained with mlpack and evaluate it with TensorFlow, or take a model trained with PyTorch, and evaluate it with mlpack (or any other combination).

The goal of this project would be to create a "translation layer" between mlpack and other libraries, so that someone could transform mlpack models into TensorFlow models or vice versa.  TensorFlow is not the only possible target---other good ones could include Keras, PyTorch, or MXNet.  (Or even others!)

Since this code is likely to have code specific to the other libraries, we should avoid putting it in the main mlpack repository and so instead this will involve the creation of an entirely new repository for the "translator".  When it's ready, perhaps it could be used something like this:

```
$ python train_model_with_tensorflow.py --model-output-file tensorflow_model.h5
$ mlpack_converter -f TensorFlow -t mlpack -i tensorflow_model.h5 -o mlpack_model.bin
$ mlpack_nn -i mlpack_model.bin -T test_points.csv -p output_predictions.csv -v
```

Of course, that's just a basic idea.  Maybe what you are thinking is a little different than that, and that's okay!  In fact, maybe an idea here would be to look into the ONNX project and see how we can interface with it with mlpack:

https://github.com/onnx/onnx


**difficulty**: 6/10

**deliverable**: a repository containing a code that compiles to a program that translates to and from a target language (or multiple target languages), including tests to ensure that everything is working right

**necessary knowledge**: how to use mlpack's neural network code, how to use the target library's code, how to serialize models in mlpack, the representations of layers in the target library

**recommendations for preparing an application**: You'll need to be an expert on how mlpack neural networks are stored on disk and in memory, so you should familiarize yourself with that code.  Whatever library you want to translate from may represent neural networks differently---for instance, mlpack puts activations as separate layers, whereas Keras may include those in a layer.  So you will need to know how basic layers are represented, since you may need to have some "translation" between the two architectures.  When you apply, be sure to specify the types of models that you'll be able to translate between, what you'll do if you encounter a layer you don't know about, and the exact "translations" between types of layers.  It'll be really important to test this translator too, so be sure to put some thought into your testing strategy.  Whatever library we are translating to may change over time, so ideally if the representation of their models changes, we're going to want to be sure that our tests break if our code is not adapted accordingly.

**potential mentor(s)**: Ryan Curtin, Atharva Khandait

**relevant issue(s)**: [#1254](http://github.com/mlpack/mlpack/issues/1254) isn't done yet, and would be a great place to get started, since having a command-line program that runs neural networks for mlpack would be really helpful for the project.

mlpack on RPi and other resource-constrained devices
----------------------------------------------------

Increasingly in data science projects it's important to be able to deploy the trained models onto some small device, like, perhaps, a Raspberry Pi, or an IoT-enabled security camera, or an embedded router, or some other computing device that doesn't have much RAM.  But a modern project like mlpack, with its dependencies, can be a little hard to get onto these devices because it can have a big footprint!  When I compile `mlpack_test` on my system, it's 44 MB!  (And its dependencies, like OpenBLAS, are pretty big too!)

<p align="center">
<img src="http://ratml.org/misc_img/fritz_rpi2.jpg" width="600" alt="Ryan's hand holding a Raspberry Pi with cat watching">
</p>

Now, to some, like my cat (pictured above), it might be exciting to some to put mlpack on things like a Raspberry Pi, but personally I like vintage computers and I think it would be **way** more exciting to put mlpack on the 386 I have sitting on my floor:

<p align="center">
<img src="http://ratml.org/misc_img/386.jpg" width="250" alt="386"> <img src="http://www.ratml.org/misc_img/mlpack_5.25.jpg" width="250" alt="floppy disk">
</p>

I would love to be able to put some mlpack algorithm (like, say, `mlpack_knn`) on that 5.25" floppy and get it running on that 386.  But... that means we only have 1.2 MB to store mlpack and all of its dependencies!  Can we even do that?  That is the challenge of this project.

It could also be really cool to get mlpack running on something like a [VoCore](https://vocore.io/), and I'll happily buy one and set it up for a student to use.  I'll also make anything else in my collection available to play with remotely (an old Sun SparcStation 10, a SunBlade 350, an SGI Octane, an SGI Onyx, a 486 that I have to get a new motherboard for, my MIPS router, old phones, a Nokia N810 (does that thing even still work?), anything else I can dig up...), and I can serve as the onsite hands to burn the mlpack floppy and put it in the 386.

And if you aren't interested in vintage computing, well, maybe I can dig up something newer.  But it will still be resource-constrained, since that's the point of the project!  mlpack would be really useful for real-world applications if someone could train their model on a powerful desktop with mlpack, but then still be able to run it out in the field on whatever is available to them.  1.2 MB is an ambitious goal for sure.  How do we get there?  Below are some ideas:

  1. See what compiling with `-Os` gets us.  (You can do that way before the project starts, that might be a nice warmup and it shouldn't take long.)
  2. Statically link mlpack against all its dependencies and strip unused code.
  3. Find any unused functions that are being compiled into mlpack programs and strip them too.
  4. Identify excessive RAM usage for resource-constrained devices, once the program is running.
  5. Set up QEMU with some limited systems that might serve as decent test beds.

That's just a starting point.  It would be up to you to figure out how to proceed with this one, and in the end the goal would be that we could not only get mlpack running on the 386, but have a nice writeup detailing how we did it, and we could make it easy for others to get mlpack models running on their resource-constrained devices.

**difficulty**: 6/10

**deliverable**: build system changes for mlpack that allow it to be run on severely resource-constrained devices, a nice writeup of how it can be adapted for other uses, and perhaps a 5.25" floppy disk with some mlpack algorithm on it :)

**necessary knowledge**: a good knowledge of C++ and low-level Linux details; linker knowledge and systems knowledge is a necessity; machine learning knowledge is somewhat helpful but not a huge prerequisite; cross-compilation will be necessary so you will need to know how to do that

**recommendations for preparing an application**: You should strive to submit an application that shows that you have a plan for how to put mlpack on something really small.  Ideally you should have already played with mlpack enough to have identified how large the applications built with mlpack already are, and how large their dependencies are.  It will be crucial here to provide a good plan of how to approach the problem, since after all before you do the work you can't know how small mlpack will be after each improvement you make.  

**potential mentor(s)**: Ryan Curtin, Marcus Edel

Reinforcement learning
--------------------

Back in 2015 DeepMind published their landmark Nature [article](https://arxiv.org/abs/1312.5602) on training deep neural networks to learn to play Atari games using raw pixels and a score function as inputs. Since then there has been a surge of interest in the capabilities of reinforcement learning using deep neural network policy networks; and honestly who didn't always wanted to play around with RL on their own domain specific automation tasks. This project revitalizes this desire and combines it with recent developments in reinforcement learning to train neural networks to play some of the unforgettable games. In more detail, this project involves implementing different reinforcement methods over the course of the summer. A good project will select one or two algorithms and implement them (with tests and documentation. Note while in principle, the implementation of an agent that can play one of the Atari games is quite simple, this project concentrates more on the recent ideas, e.g:

- **Accelerated Methods for Deep Reinforcement Learning:** [Accelerated Methods for Deep Reinforcement Learning](https://arxiv.org/pdf/1803.02811.pdf) Investigate how to optimize existing deep RL algorithms for modern
computers, specifically for a combination of CPUs and GPUs.

- **Actor Critic using Kronecker-Factored Trust Region:** [ACKTR](https://arxiv.org/pdf/1708.05144.pdf) uses an approximation to compute the natural gradient update, and apply the natural gradient update to both the actor and the critic.

- **Rainbow: Combining Improvements in Deep Reinforcement Learning:** [Rainbow: Combining Improvements in Deep Reinforcement Learning](https://arxiv.org/pdf/1710.02298.pdf) examines six extensions to the standard DQN algorithm (Double Q-learning, Prioritized replay, Dueling networks, Multi-step learning, Distributional RL, Noisy).

- **Proximal Policy Optimization Algorithms:** The PPO method was released by [OpenAI](https://arxiv.org/pdf/1707.06347.pdf) in 2017, and it made a splash by it's state of the art performance, while being much easier to implement.

- **Persistent Advantage Learning DQN:** In [Google’s DeepMind group](https://arxiv.org/abs/1512.04860) presented a novel RL exploration bonus based on an adaptation of count-based exploration for high-dimensional spaces. One of the main benefits is that the agent is able to recognize and adjust its behaviors efficiently to salient events.

The algorithms must be implemented according to mlpack's neural network interface and the existing reinforcement learning structure so that they work interchangeable. In addition, this project could possibly contain a research component -- benchmarking runtimes of different algorithms with other existing implementations.

<p align="center">
<img src="https://kurg.org/media/conv_agent.png" alt="robot arm rl">
</p>
<p align="center">
<sup><a href="https://skymind.ai/wiki/deep-reinforcement-learning">A Beginner's Guide to Deep Reinforcement Learning</a></sup>
</p>

*Note: We already have written code to communicate with the OpenAI Gym toolkit. You can find the code here: [https://github.com/zoq/gym_tcp_api](https://github.com/zoq/gym_tcp_api)*

**difficulty:** 7/10

**deliverable:** Implemented algorithms and proof (via tests) that the algortihms work with the mlpack's code base.

**necessary knowledge:** a working knowledge of neural networks and reinforcement learning, willingness to dive into some literature on the topic, basic C++

**recommendations for preparing an application:** To be able to work on this you should be familiar with the source code of mlpack, especially: [src/mlpack/methods/reinforcement_learning/](https://github.com/mlpack/mlpack/tree/master/src/mlpack/methods/reinforcement_learning). We suggest that everyone who likes to apply for this idea, compile and explore the source code including the tests: [src/mlpack/tests/](https://github.com/mlpack/mlpack/tree/master/src/mlpack/tests/). If you have more time, try to review the documents linked below, and in your application provide comments/questions/ideas/tradeoffs/considerations based on your brainstorming.

**relevant tickets:** none are open at this time

**references:** [Deep learning reading list](http://deeplearning.net/reading-list/), [Deep learning bibliography](https://memkite.com/deep-learning-bibliography/), [Playing Atari with deep reinforcement learning](https://arxiv.org/abs/1312.5602)

potential mentor(s): Manish Kumar, Marcus Edel

Algorithm Optimization
----------------------

mlpack is renowned for having high-quality, fast implementations of machine learning algorithms.  To this end, since 2013, we have maintained a benchmarking system that is able to help us show mlpack's efficient implementations.  However, it is always possible to make these implementations a bit faster.  Below is some example output from a recent run of the benchmarking system on some logistic regression problems.

<p align="center">
<img src="http://www.ratml.org/misc_img/lr_mammography.png" alt="logistic regression benchmark example">
</p>

Your goal in this project would be to choose a machine learning algorithm that you are interested in and knowledgeable about, then set up a series of datasets and configurations that allows you to provide a nice benchmarking view like the one above, and iteratively improve the mlpack implementation, hopefully until it is the fastest.  This could involve high-level optimizations like simply avoiding unnecessary calculations or changing default parameters when needed, or lower-level optimizations like checking that SIMD autovectorization is happening and avoiding small memory allocations and copies, and even algorithm-level optimizations like clever approximations.  Almost certainly any successful project here will involve a lot of time with a profiler.

The finished product should be mergable code, but more importantly the benchmarking output, which can allow users to quickly see and understand that mlpack's implementation is good.

**difficulty**: 3/10-10/10, depending on the algorithm chosen and the level of interest

**deliverable**: improved implementation and benchmarking configuration providing a relevant and clear comparison of mlpack to other implementations

**necessary knowledge**: a good knowledge of C++ and Armadillo, knowledge of how to use a profiler, in-depth knowledge of the algorithm to be optimized, strong familiarity with the existing implementation of the algorithm to be optimized

**recommendations for preparing an application**: You should definitely be familiar with the source code of the algorithm you are interested in working with, and it would not be a bad idea to do some preliminary benchmarking and possibly submit a simple pull request with an improvement (if there is low-hanging fruit that could be easily optimized).  When we evaluate these applications it will be important to see a clear plan for progress, so that we can avoid the project "getting stuck".

**potential mentor(s)**: Ryan Curtin, Shikhar Jaiswal


String Processing Utilities
---------------------------

**description:** mlpack and many other machine learning libraries are built upon a core of LAPACK- and BLAS-like algorithms that expect numeric data (specifically, single or double precision numeric data).  But much of today's interesting data is in other formats, such as dates or strings.  Some machine learning libraries handle this by writing generic algorithms that can also support types like strings; but this can cause huge runtime penalties.  Instead it is better to provide some utilities that can convert string datatypes (or other datatypes) to the numeric datatypes required by the algorithms implemented in mlpack.

For the sake of simplicity, let's assume that we have some string "hello world hello everyone".  Typically a user may want to encode this in many different ways.  Below are two simple possibilities.

 - **dictionary encoding**: here we simply assign a word (or a character) to a numeric index and treat the dataset as categorical.  So our example string "hello world hello everyone" would map to [0 1 0 2] where 0 = "hello", 1 =
"world", and 2 = "everyone" if we were encoding words.

 - **one-hot dictionary encoding**: here, we encode each word as a k-dimensional vector where only one dimension has a nonzero value, and k is the number of words in the dictionary.  So our example string "hello world hello everyone" would map to

```
    [[1 0 1 0]
     [0 1 0 0]
     [0 0 0 1]]
```

   where the first row is 1 if the word is "hello" and 0 otherwise, the second row is 1 if the word is "world" and 0 otherwise, and the third row is 1 if the world is "everyone" and 0 otherwise.

Other useful encodings might be TF-IDF or related techniques.

We want users to be able to convert seamlessly between these representations, in different languages.  Therefore, we might imagine some functionality like the following:

```
class DictionaryEncoding
{
 public:
  // ...
              
  /**
   * Use dictionary encoding to fill the 'output' matrix with numeric data.
   *
   * ...
   */
  void Encode(const std::vector<std::string>& strings,
              std::map<size_t, std::string>& mappings,
              arma::Mat<eT>& output);
};
```
This has some similarity to the `NormalizeLabels()` function found in 
`src/mlpack/core/data/normalize_labels.hpp`, but takes the idea somewhat further
in that it makes the encoding and decoding process classes of their own.

On top of this, this could be integrated with the preprocessing utilities to 
provide a command-line program and Python binding that can convert a dataset of
labels to a numeric dataset that can then be used with mlpack algorithms (or 
other algorithms).  Below is a demo of what we might expect a user to do when 
they interact with mlpack's tools.

```
$ echo "Let's do nearest neighbor search on a dataset of sentences."
$ head -4 sentences.csv
A tetrad is a set of four notes in music theory.
Notable people with the surname include:
Gunspinning is a western art such as trick roping.
The play is a tragicomedy about a small rural town in Ireland.
$ mlpack_preprocess_encode -i sentences.csv -o sentences-numeric.csv -a "tf-idf" -e encoding.bin --strip-nonalnum --lowercase -v
[INFO ] Loading 'sentences.csv' as string data... X columns.
[INFO ] 1533 different words in the dataset.
[INFO ] Output one-hot encoded matrix is of size 1533 x X.
[INFO ] Saving output to 'sentences-numeric.csv'...
[INFO ] Saving output model to 'encoding.bin'...
$ mlpack_knn -r sentences-numeric.csv -k 1 -n neighbors.csv
```

Or they might want to use Python:

```
>>> print("Let's do nearest neighbor search on a dataset of sentences.")
Let's do nearest neighbor search on a dataset of sentences.
>>> print(sentences[0:4])
['A tetrad is a set of four notes in music theory.', 'Notable people with the surname include:', 'Gunspinning is a western art such as trick roping.', 'The play is a tragicomedy about a small rural town in Ireland']
>>> from mlpack import preprocess_encode, knn
>>> encoding = preprocess_encode(input=sentences, algorithm="tf-idf", strip-nonalnum=True, lowercase=True, verbose=True)
[INFO ] Input string data 'sentences' as string data contains 1000 columns.
[INFO ] 1533 different words in the dataset.
[INFO ] Output one-hot encoded matrix is of size 1533 x X.
[INFO ] Saving output to 'sentences-numeric.csv'...
[INFO ] Saving output model to 'encoding.bin'...
>>> knn_results = knn(reference=encoding['output'], k=1)
```

**recommendations for preparing an application:** The key to a successful project here is first defining the API that will be provided to the user.  So in your application, it should be completely clear how the user will input their strings, how they will be converted to numeric values, and then how the resulting numeric values can be converted back to strings.  It would be a good idea to make sure that your design is flexible enough to allow other conversion strategies, as well as handling data with other formats (graph data, for instance).

**difficulty:** 5/10

**deliverable:** Implemented design and algorithms, fully tested and ready for end users.

**necessary knowledge:** a working knowledge of data science and typical data processing steps, some knowledge of the mlpack automatic bindings system, C++ knowledge, and familiarity with Armadillo and string processing in C++.

**potential mentor(s)**: Ryan Curtin

Automatic bindings to new languages
-----------------------------------

As of last year, mlpack now has an automatic bindings system [documented here](http://www.mlpack.org/docs/mlpack-git/doxygen/bindings.html).  So far, bindings exist for Python, command-line programs, Markdown documentation, and PRs are in progress for Go and Julia; it would be really useful to add bindings for even more languages.

<p align="center">
<img src="https://upload.wikimedia.org/wikipedia/commons/2/21/Matlab_Logo.png" width=120px> <img src="https://www.r-project.org/logo/Rlogo.png" width=120px> <img src="https://upload.wikimedia.org/wikipedia/en/thumb/3/30/Java_programming_language_logo.svg/419px-Java_programming_language_logo.svg.png" width=120px> <img src="http://gameover.co.in/wp-content/uploads/2015/04/scala-programming-language.jpg" width=120px>
</p>

A couple ideas for languages are given above---MATLAB, Octave, R, Java, Scala.  But these are certainly not the only language for which bindings could (and should) be provided.

For this project, once you select your target language, you will have to design a handful of components:

 * The build system workflow and CMake infrastructure so that the bindings are properly built.  i.e., for the command-line bindings, this is a single-step compilation, but for Python, this involves generating a Cython .pyx file, generating a setuptools setup.py file, then compiling the Cython bindings.

 * Handling and conversion of the different types from the input language.  It's extremely important that matrices aren't copied during this step, so it is important to think this through beforehand as that may guide the design of the bindings in other ways.

 * Generation of the code for the target language from the PARAM_*() macros and PROGRAM_INFO() macros.

Any design process should certainly start by looking at the existing bindings, and thinking about how to make a proof-of-concept to the new language.  It's important to use the existing automatic bindings system so that the bindings we do provide in the files like `logistic_regression_main.cpp` and others can work for all languages.  So, unfortunately, hand-written bindings for each language will not suffice here, since they are difficult to maintain and keep in sync.

**difficulty**: 6/10

**deliverable**: working and tested binding generator to the target language, plus some simple examples of how they can be used for user documentation

**necessary knowledge**: a strong knowledge of the details of the target language is necessary, as well as familiarity with the existing automatic bindings system

**recommendations for preparing an algorithm**: Start with the basics; think about how you would hand-write an efficient binding to the target language, and perhaps prepare a simple proof-of-concept for a binding with the same functionality as of the simple programs like `src/mlpack/methods/pca_main.cpp`. Then, think about how you would automatically generate that hand-written binding from the sources in `pca_main.cpp`, and this will guide the design that you will use for the automatic binding generator to your target language.  In your application, be sure to include a reasonable level of detail about the implementation; specifically, how the overall generator will work, how unnecessary copies will be avoided, how users will interact with the bindings, and so forth.

**references**: [automatic bindings documentation](http://www.mlpack.org/docs/mlpack-git/doxygen/bindings.html)

**potential mentor(s)**: Ryan Curtin


Improvement of tree traversers
------------------------------

**description:** Many of mlpack's machine learning methods are dual-tree algorithms.  These dual-tree algorithms are abstracted in such a way that they all use the same tree traversal methods.  If these traversers could be improved, this would result in runtime gains for all tree-based mlpack methods.  This requires a lot of abstract thought in very weird ways and often debugging and profiling tree traversers is fraught with sadness.

**deliverable:** demonstrably improved runtime for tree-based methods

**difficulty:** 9/10

**necessary knowledge:** very in-depth C++ knowledge and understanding of tree structures; familiarity with machine learning methods is helpful

**relevant tickets:** [#235](../issues/235)

**potential mentor(s):** Ryan Curtin

Essential Deep Learning Modules
----------------------------------------

**description:** In the past years Deep Learning has markedly attracted a lot of attention in the Machine Learning community for its ability to learn features that allow high performance in a variety of tasks. For example, DeepMind has shown that neural networks can learn to play Atari games just by observing large amounts of images, without being trained explicitly on how to play games. This project involves implementing essential building blocks of deep learning algorithms based on the existing neural network codebase. A good project will select a some of the architectures and implement them (with tests and documentation) over the course of the summer. This could include Restricted Boltzmann Machines (RBM) and training algorithms, Deep Belief Networks (DBN), Radial Basis Function Networks (RBFN) and Bidirectional Recurrent Networks (BRN). Generative Adversarial Networks (GAN). The architecture should be designed to build a foundation to integrating many more models including support for other state-of-the-art deep learning techniques. Note this project aims to revisit some of the traditional models from a more modern perspective e.g.:

- **RBM:** [Spike and slab restricted boltzmann machine](http://www.jmlr.org/proceedings/papers/v15/courville11a.html)
- **RBFN:** [Back to the Future: Radial Basis Function Networks Revisited](http://jmlr.org/proceedings/papers/v51/que16.html), [Learning methods for radial basis function networks](http://www.sciencedirect.com/science/article/pii/S0167739X04000378)
- **BRN:** [Bidirectional Recurrent Neural Networks](http://dl.acm.org/citation.cfm?id=2205129)
- **GAN:** [Improved Techniques for Training GANs](https://arxiv.org/abs/1606.03498), [Stacked Generative Adversarial Networks](https://arxiv.org/abs/1612.04357)

**deliverable:** Implemented deep learning modules and proof (via tests) that the code works.

**difficulty:** 6/10

**necessary knowledge:** a working knowledge of what neural networks are, willingness to dive into some literature on the topic, basic C++

**recommendations for preparing an application:**
Being familiar with the mlpack codebase, especially with existing neural network code is the first step if you wish to take up this task. We suggest that you build mlpack on your system and explore the functionalities. Take a look at the different layers and basic network structures. When you prepare your application, provide some comments/ideas/tradeoffs/considerations about your decision process, when choosing the models you want to implement over the summer.

**relevant tickets:** [#1207](../issues/1207), [#1437](https://github.com/mlpack/mlpack/pull/1437), [#1477](https://github.com/mlpack/mlpack/pull/1477), [#1558](https://github.com/mlpack/mlpack/pull/1558)

**references:** [Deep learning reading list](http://deeplearning.net/reading-list/), [Deep learning bibliography](https://memkite.com/deep-learning-bibliography/)

**potential mentor(s):** Marcus Edel, Mikhail Lozhnikov, Shikhar Jaiswal

Profiling for Parallelization
---------------------------------

Efficiency and scalability is very important for the users of mlpack.

Some of our algorithms, such as the DTree (`methods/det`) and LSH (`methods/lsh`) already employ parallelism through OpenMP, to speed things up without complicating the codebase too much. Unfortunatelly, there's still a lot of algorithms implemented in mlpack that currently only utilize a single core.

For this project, you will explore the mlpack codebase, and identify algorithms that you can parallelize with OpenMP so we can take advantage of the multiple cores most machines have.

There are multiple ways mlpack could employ parallelism. Some of these are:

 * Replacing the embarassingly parallel sections, for example code that performs the same computation for multiple data, with parallel code.
 * Substituting the algorithm itself with a parallel version, that works for 1 or more threads (since some users might still want to use the singlethreaded code).
 * Identifying and parallelizing bottlenecks in the core libraries of mlpack - this might offer significant performance boost for many algorithms, however it may be difficult to test, and might end up being underwhelming in most situations, since mlpack relies on OpenBLAS (under Armadillo) for all our matrix computations. (OpenBLAS is already multi-threaded)

Furthermore, another contribution could be identifying thread-unsafe sections of code in the core libraries, and modifying it to make it thread-safe. This will have significant impact for future developers, since it will be easier for them to write parallel code. (once the sequential version has been thoroughly debugged)

**difficulty:** 5/10 - 9/10, depending on the chosen approach(es).

**deliverable:** Implemented parallel versions of the selected algorithms in OpenMP. Correctness tests. Benchmarking of the parallel algorithm versions for comparison with other libraries and past performance. You can take a look at the [Better benchmarking](#better-benchmarking) project description and https://github.com/zoq/benchmarks for more information on the benchmarking tool mlpack uses.

**necessary knowledge:** Methods for profiling source code. C++ working knowledge. Parallelization techniques (preferably OpenMP).

**relevant tickets:** 173

**potential mentor(s):** Ryan Curtin

**recommendations for preparing an application:** The project description is vague. A good proposal will solidify some of the ideas, and propose both what parts of the code base need changing and what needs to be added to the API - as mentioned, users might not want to employ this feature.

Application of ANN Algorithms Implemented in mlpack
-----------------------------------------------
Over the course of last couple of years various ANN (Artificial Neural Network) algorithms have been implemented
as a part of mlpack. This project will concentrate on applying some of these algorithm to certain datasets to 
see how they fare. This will allow us to show (off!) the potential usage of mlpack through various real world domains. But like string theory, there are extra dimensions to this projects. 
  * 1 - When I am new to any library I learn a great deal about the API seeing example code rather than documentations.
  * 2 - Project such as these would establish a certain robustness. We will be able to provide sample learning curves and code snippets through blogs. 
  * 3 - Cool graphs will keep the summer enjoyable. Samples such as pictures, sounds, shakespeare english, or playing game with RL framework, everything is welcome here.

<p align="center">
<img src="http://kurg.org/media/model_zoo.jpg" width="400" alt="PSO Illustration">
</p>
<p align="center">
<sup><a href="https://github.com/mlpack/models">mlpack's - Model Zoo</a></sup>
</p>

The project should try to expand in all these dimensions and hopefully plan to end it better than Interstellar itself. Any form of ANN application will be accepted here, but some super cool ideas to get you thinking -
  * Using RNNs to model mlpack itself. Can we model C++ or its style used in mlpack? Can we generate any sample code that looks "okay"?
  * Last year's GSoC gifted us with VAE implementation, that opens up image modelling. Could even try connecting it with LSTM to model time dependent data. 
  * To be continued...

**difficulty:** mlpack-Complete, at least as "hard" as any other GSoC project. Just kidding... Difficulty will depend on the algorithms selected for implementation. 

**necessary knowledge:** Familiarity with general NN algorithms and analyzing results with plotting tools. Being able to hack around mlpack ANN and RL codebase. 

**relevant tickets:** None so far

**potential mentor(s):** Marcus Edel, Sumedh Ghaisas, Shikhar Jaiswal

Quantum Gaussian Mixture Models
----------------------------------
(No quantum computer or simulator Required!) Gaussian Mixture Models, or GMMs, are used widely across many domains of machine learning. In classical GMM, the data distribution is thought of to be a mixture of many independent gaussian distributions. In this project, we will tackle the word 'independent' and see if we can gain some advantage in modelling. In classical GMMs, probability of point A belonging to cluster C1, P(A|C1) does not affect P(A|C2), but instead while training EM will take this into consideration while maximizing the likelihood of the data. But what if we make P(A|C1) depend on P(A|C2)? Do we get more expressive power? Or is it just another way of expressing the same problem? 
A very unique solution comes up through quantum mechanics, more specifically wave functions. [This paper](https://arxiv.org/pdf/1612.09199.pdf) explains the idea in details. In short, we will be modelling, each cluster as a wave, squaring of which will produce the distribution comparable to classical case of GMM. Rather than mixing the distribution we will be mixing the underlying wave functions. The data distribution will be the square of this mixed wave functions. This will allow the data distribution to take multitude of forms as mixing of waves will form interference patterns based on the phase angle between these waves. Although, optimizing such a case for multi cluster is not tractable yet, the case with 2 cluster could be optimized with EM algorithm as the paper explains.

<p align="center">
<img src="https://i.stack.imgur.com/mMIhr.png" width="400" alt="Wave Interference">
</p>
<p align="center">
<sup><a href="https://github.com/mlpack/models">Wave Interference Pattern</a></sup>
</p>

One obvious advantage that I see is wider phase angle between cluster will cancel out the waves and may zero probability regions, I cannot imagine any situation where this can be produced by classical model. Such zero probability regions will be useful in many models, especially latent space modelling. The project will first concentrate on implementing QGMM for the case of 2 classes and go on to compare QGMM with classical GMM on various fronts - 
 * Sample efficiency - how fast it trains
 * Accuracy - how better it models the data
 * Edge cases - What can QGMM model that GMM cannot, and vice versa
With all this information we will finally decide if any extra expressive power is attained by QGMM. And with some luck, we should be able to solidify this idea over the summer.

**difficulty:** 8/10 

**necessary knowledge:** Basic math involved in GMM and EM. Basic interest in quantum physics. No special quantum physics knowledge required expect for the wave function described aptly in [QGMM paper](https://arxiv.org/pdf/1612.09199.pdf). 

**relevant tickets:** None so far

**potential mentor(s):** Sumedh Ghaisas

Build System (CMake) Modernization 
--------------------
mlpack is used and devleoped in a wide variety of contexts. As a result of this, the CMake configuration files have to support different operating systems, compilers, and library paths. While the current solution works sufficiently, users with even slightly nonstandard setups often have a difficult time building mlpack from source. In addition, some suboptimal compromises have been made, such as preventing the system to search for boost-cmake. 
Luckily, CMake has seen some new features in 3.0.0 and forward which can be used to fundamentally restructure the build process to be clearer and more portable.
Note that the mlpack build process is reasonably complex and includes multiple other language bindings.

**difficulty:** 4/10

**deliverable:** working CMakeList files matching modern conventions

**necessary knowledge:** build system tools such as cmake and makefiles. Some resources for "modern" CMake can be found [here](https://cliutils.gitlab.io/modern-cmake/), [here](https://pabloariasal.github.io/2018/02/19/its-time-to-do-cmake-right/), and [here](https://gist.github.com/mbinna/c61dbb39bca0e4fb7d1f73b0d66a4fd1)

**relevant tickets:** [#2113](../issues/2113)

**potential mentor(s):** Ryan Birmingham

**recommendations for preparing an application:** It may be a good idea to prepare or adapt a simple project or proof of concept which uses "modern" CMake, to demonstrate an understanding of the requirements of this project.
