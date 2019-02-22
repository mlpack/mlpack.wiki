# Introduction

Software testing is an integral part of development workflow of every major piece of technology that you see around. Naturally, it is one of the core guidelines to write unit tests and mlpack follows the same ideology in our `tests` submodule. We all make mistakes, and introducing tests not only helps to realize those mistakes, it also makes the review process much faster. A proper test framework also ensures that one does not simply disturb the higher-level API correctness, while meddling with the lower level stuff, saving a huge amount of time.

It is also worth noting, that while it is great to follow all of these mentioned guidelines, a number of them are open to interpretation depending upon unique situations. So we highly encourage people to start a conversation whenever in doubt. Shall we begin?

## Objective and Limits

The end goal of software testing is to provide as much code coverage as possible for every line of code written. mlpack wouldn't be useful at all if simply the code you wrote is wrong; wrong code is subjectively much worse than no code at all. A good test suite would aim to test the logical (it arrives at the correct solution) and semantic (it arrives at the solution using the correct methodology) aspects of the code. Syntactical checking is provided by the compiler, so we do not worry about that. However, there are still hurdles to realizing this objective. With mlpack, we expect contributors to provide valid test-cases, which itself is an error prone task, especially in situations where manual calculation is hard. Furthermore, valid test-cases only test the logical correctness of the code, semantical issues can arise as well. Take the following piece of code from a previous case seen in mlpack,

### Logically Correct but Semantically Incorrect
```
Incorrect
g.each_col() += arma::sum(norm.each_col() % -stdInv, 1) + var % arma::mean(-2 * inputMean, 1) / input.n_cols;

Correct
g.each_col() += (arma::sum(norm.each_col() % -stdInv, 1) + (var % arma::mean(-2 * inputMean, 1))) / input.n_cols;
```

The above piece of code is used while computing the backward function of Batch Normalization layer. On a quick look, it doesn't seem to be radically different in the two cases, however, there is a subtle difference,

```
Assuming,
a = arma::sum(norm.each_col() % -stdInv, 1); 
b = var % arma::mean(-2 * inputMean, 1);
c = input.n_cols;

Incorrect
g.each_col() += a + b / c; or more simply, g.each_col() += a + (b / c);

Correct
g.each_col() += (a + b) / c;
```
What's even scarier is that for the existing test case, the above two virtually provided the same output (logical correctness). Such implementations are quite hard to analyze and debug, and often go unnoticed by the developers who implement them. Hence, we also request our contributors to be patient with the review process, we just don't want to rush and end up shipping faulty code.

## Good Test Sources

Ideally, the best source of logical tests are values computed manually by defining the methodology implemented in code, and plugging in some random cases. However, these are error prone too, since the number of test cases one may implement are limited and might not cover all the corner cases. We may suggest you to implement some of the original test routines and architectures used by the authors of the said technique, since these tend to be the most scrutinized aspects of their work. Finally, in cases where none of the above are viable options, one can look up for the test cases implemented in other major libraries (PyTorch, Tensorflow and the rest), and replicate their results. This is the least preferred approach to writing test cases, but comes in handy in certain scenarios. For example, take the following cases:

### Manual Computation
```

```

### Authored Test Cases
```

```

### External Libraries
```
You have recently implemented the module for computing 2D convolutions on the given matrix, however,
it is cumbersome to manually compute the different test cases with different parameters (stride,
filter size, padding and so on). Also, since it is a general functionality, you couldn't find any authored
publications with test cases for the same. As a last resort, you can head to tensorflow.nn.conv_2d()
(https://www.tensorflow.org/api_docs/python/tf/nn/conv2d) and pass the input matrix and other parameters
and record the result, later using it as a test case for the results generated from your implementation.
```

## Reporting and Analyzing Failures

