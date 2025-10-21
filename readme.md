# Model-Aware Data Cleaning: A Scalable Cleaning Framework for Enhancing SVM Performance and Data Quality

# Overview
Data cleaning is essential for building reliable AI systems. Existing approaches often optimize intrinsic data properties and fall short when the goal is to improve downstream model performance on large data with mixed errors. 



**MADClean**, a model aware data cleaning framework that jointly improves data quality and downstream SVM performance. MADClean formally defines the problem and proves NP-completeness; applies the $\varepsilon$-constraint method to convert the multi-objective into a single-objective problem solved by dynamic programming; and mitigates overfitting to the training set by modeling noise with a Gaussian mixture. Building on sample importance to the SVM, a greedy strategy approximates the dynamic-programming solution and achieves exponential reduction of the search space. When partially clean data are available, a reinforcement learning strategy optimizes validation performance, further alleviating overfitting and improving SVM outcomes.


The repository includes:
- **Real-world native datasets** used by MADClean for testing.
- **MADClean scripts** that correspondings to MADClean, MADClean-appr and MADClean-RL.

# Dataset Information

The following table summarizes the version of data used in MADClean:

| Version  | Function                                                                    |
|----------|----------------------------------------------------------------------------------|
| dirty | The version originally obtained. |
| vectorized  | For SVM, the version transform the original one to nummerical data. The version is used as the clean data. |
| inject errors    | The version id suffixed with "_type_x", indicating the injection of "x" percent of "type" error. |
| candidates   | MADClean choose candidates according to model performance and data quality. This version provides candidates for MADClean to choose for better clean. |



# MADClean scripts overview.

We implemented scripts dp.py, dp_greedy.py and mad_rl.py, which respectively represent MADClean, MADClean-appr and MADClea-RL.

## Scripts
- `dp.py`: implements MADClean algorithm using dynamic programming. The model performance is optimized under the constrains of data quality, data importance and cleaning cost.
- `dp_greedy.py`: implements MADClean-appr algorithm, which devide the data based on their importance. The high-impact data after division is processed using the greedy algorithm, while the low-impact data is handled with the dp algorithm.
- `mad_rl.py`: implements the MADClean-RL algorithm. In the scenario where the validation set is available, the validation set performance was used as the feedback for the policy gradient algorithm, the constraints were transformed into penalty terms, and reinforcement learning was utilized to simultaneously optimize the model performance and data quality.
- `edis.py`: implements the overfitting estimation strategy. The erroneous data was separated into a Gaussian distribution of clean data and a uniform distribution of erroneous data. The Gaussian distribution of the correct data was estimated, thereby determining the fitting of the data to the correct distribution and assessing the degree of overfitting.
- `dq_acc.py`: evaluates the data quality, use it as a reference for the constraints in MADClean and MADClean-appr, and as a reference for the penalty terms in MADClean-RL, so as to ensure the data quality of the final cleaning result.
- `error_detect.py`: identifies the erroneous data in the test results and prepare for the next step of data cleaning as needed.
- `data_prepro.py`: preprocesses the data using methods from the field of machine learning, and further determine the degree of retention of data features.