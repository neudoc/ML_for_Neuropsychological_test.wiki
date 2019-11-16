Welcome to the pages of Understanding basics of artificial neural network without complicated mathematics.
## Title: Artificial Neural Network: Understanding Basic Concepts without Mathematics.
[PubMed Link](https://www.ncbi.nlm.nih.gov/pubmed/30906397)
### *Abstract*
Machine learning is where a machine (i.e., computer) determines for itself how input data is processed and predicts outcomes when provided with new data. An artificial neural network is a machine learning algorithm based on the concept of a human neuron. The purpose of this review is to explain the fundamental concepts of artificial neural networks.



Welcome to the ML_for_Neuropsychological_test wiki!
This is an algorithm presented in an article.
## Title: Detection of cognitive impairment using a machine-learning algorithm
[PubMed Link](https://www.ncbi.nlm.nih.gov/pubmed/30464478)

### *Abstract*
**Purpose:** The Mini-Mental State Examination (MMSE) is one of the most frequently used bedside screening measures of cognition. However, the Korean Dementia Screening Questionnaire (KDSQ) is an easier and more reliable screening method. Instead, other clinical variables and raw data were used for this study without the consideration of a cutoff value. The objective of this study was to develop a machine-learning algorithm for the detection of cognitive impairment (CI) based on the KDSQ and the MMSE. **Patients and methods:** The original dataset from the Clinical Research Center for Dementia of South Korea study was obtained. In total, 9,885 and 300 patients were randomly allocated to the training and test datasets, respectively. We selected up to 24 variables including sex, age, education duration, diabetes mellitus, and hypertension. We trained a machine-learning algorithm using TensorFlow based on the training dataset and then calculated its accuracy using the test dataset. The cost was calculated by conducting a logistic regression. **Results:** The accuracy of the model in predicting CI based on the KDSQ only, the MMSE only, and the combination of the KDSQ and MMSE was 84.3%, 88.3%, and 86.3%, respectively. For the KDSQ, the sensitivity for detecting CI was 91.50% and the specificity for detecting normal cognition (NL) was 59.60%. The sensitivity of the MMSE was 94.35%, and the specificity was 59.62%. When combining the KDSQ and the MMSE, the sensitivity for detecting CI was 91.5% and the specificity for detecting NL was 61.5%. **Conclusion:** The algorithm predicting CI based on the MMSE is superior. However, the KDSQ can be administered more easily in clinical practice and the algorithm using KDSQ is a comparable screening tool.

#### The Python and TensorFlow code using CREDOS (Clinical Research Center for Dementia of South Korea study) data to predict Cognitive impairments
```python
import numpy as np 
import tensorflow as tf

# each set was developed to create feature (x_data) and outcome (y_data) variables 
xy = np.loadtxt(‘CRCD_KDSQ_MMSE_train.txt’, unpack=True, dtype=‘float32’) 
x_data = xy[0:-1] 
y_data = xy[-1]

# model training with the training dataset 
X = tf.placeholder(tf.float32) 
Y = tf.placeholder(tf.float32)

W = tf.Variable(tf.random_uniform([1, len(x_data)], -1.0, 1.0))

h = tf.matmul(W, X) 
hypothesis = tf.div(1., 1. + tf.exp(-h))

cost = -tf.reduce_mean(Y * tf.log(hypothesis) + (1 - Y) * tf.log(1 - hypothesis))

a = tf.Variable(0.15) 
optimizer = tf.train.gradientDescentOptimizer(a) 
train = optimizer.minimize(cost)

init = tf.initialize_all_variables()

sess = tf.Session()
sess.run(init)

for step in range(10501):
    sess.run(train, feed_dict={X: x_data, Y: y_data})
    if (step % 20) == 0:
        print(step, sess.run(cost, feed_dict={X: x_data, Y: y_data}), sess.run(W))

# calculation of the accuracy with the test dataset 
xy = np.loadtxt(‘CRCD_KDSQ_MMSE_test.txt’, unpack=True, dtype=‘float32’) 
x_data = xy[0:-1] 
y_data = xy[-1]

print (sess.run(hypothesis, feed_dict={X: x_data, Y: y_data}))

answer = tf.equal(tf.floor(hypothesis +0.4), Y) accuracy = tf.reduce_mean(tf.cast(answer, “float”)) print (“Accuracy: ”, accuracy.eval(session=sess, feed_dict={X: x_data, Y: y_data})) 
sess.close()

```
  