# rascpy
- The rascpy project has supplemented and improved existing statistical methods in order to provide data analysts and modelers with a more accurate and convenient algorithmic framework.  
- One major application area is credit risk management. rascpy provides statistical algorithms that are more accurate and easier to use than existing libraries, such as risk scorecard, bidirectional (linear/logistic) stepwise regression, optimal binning, automatic parameter search for ensemble trees, the Impute algorithm for filling and transforming complex data with both missing and special values, high-dimensional stratified sampling, and rejection inference.  
**Project evolution process:**
- Phase 1 (ScoreConflow): Provides a "business instruction + unattended" scoring card model development method. The original intention of the rascpy project is to provide more accurate algorithms and more labor-saving scoring card development tools.  
- Phase 2 (Risk Actuarial Score Card): Based on the previous phase, a risk actuarial score card is provided to build a model by comprehensively considering user default, user profit level, and data cost.
- Phase 3 (Risk Actuarial Statistics): No longer limited to the development of scorecards. Instead, it focuses on refining the ways in which statistics and machine learning fall short of meeting practical needs in risk measurement. Based on the previous stage, it incorporates features such as automated hyperparameter tuning for XGBoost, high-dimensional stratified sampling, imputation algorithms for filling and transforming complex data containing both missing values and special values, as well as rejection inference.
## Project Introduction
Its main functions include:
1. Provide binning algorithms that support monotonic or U-shaped constraints.
1. In addition to user-specified constraints, rascpy can automatically identify constraints (monotonic or U-shaped) that apply to the data based on the training and validation sets. Users can export the identified results to Excel and compare them with their own understanding of the variable trends.
1. Provides a more accurate binning algorithm, resulting in a higher IV. Mathematically, this set of nodes is proven to be the global optimal node, regardless of constraints or even for categorical variables.
1. This binning algorithm can also handle complex data types where a feature contains multiple special values and null values at the same time.
1. Provides Python's bidirectional stepwise regression algorithm (including logistic regression and linear regression) and supports various constraints, such as coefficient sign, p-value, and the number of group variables to be included in the model. The entire model iteration process and the reasons for each variable not being included in the model are all exported to Excel.
1. A bidirectional stepwise regression algorithm with actuarial functionality is provided. Company profit is incorporated as part of the loss function, which simultaneously takes into account model prediction accuracy, per-user profitability, and data cost. (It has been upgraded from the testing phase to a commercially deployable stage.)
1. Provides more convenient features for filling missing values and handling special values.Common missing value filling methods can only handle missing values, but cannot handle special values, especially when the data contains both missing and special values. Special values cannot be simply equated with missing values. Simply treating special values as missing values without considering the business scenario will lead to information loss. Special values transform numeric data into a complex data type that mixes categorical and numerical data. Currently, no model can directly handle this data (although some models can produce results, they are not accurate and have no practical significance). The Impute algorithm provided by rascpy can solve this problem. The transformed data can be directly fed into any model and meet practical business requirements.
1. Provides a high-precision, high-dimensional stratified sampling function. The stratified sampling built into machine learning is relatively simple, as it only performs stratified sampling based on the target variable. This can lead to a situation where, after discretizing certain variables into equal-frequency bins based on the same nodes, the event rate of the target differs significantly between the training set and the test set. As a result, it becomes difficult to minimize the discrepancy in metrics between the training and validation sets during modeling. Without high-precision, high-dimensional stratified sampling, the only way to address this issue is to reduce model performance in order to increase model generalization.Another phenomenon is that after binning, the binning results for the training set and the validation set show considerable differences, reflected in a substantial gap in Information Value (IV). The stratified sampling method provided by rascpy.Sampling.split_cls has been tested and shown to significantly alleviate this issue. It reduces the distribution differences between the split datasets without compromising the model performance on the training set or the IV of the binned variables, thereby narrowing the performance gap between the training and validation sets. (Excessive performance differences of a model across different datasets are often caused by inconsistencies in high-dimensional joint distributions; however, due to the limitations of sampling precision, this is often treated as overfitting.)
1. Provides automatic hyperparameter tuning for XGBoost. Some automated tuning frameworks on the market produce models with a significant gap between training and validation metrics, especially in cases of small or imbalanced samples, where the difference can be extremely large. In contrast, the XGBoost automatic tuning framework provided by rascpy can significantly reduce the discrepancy between training and validation metrics.
1. Support the rejection inference model of the scorecard.
1. Support the rejection inference model of xgboost.
1. Provide model report output function, users can easily generate Excel documents for model development reports.
1. Provides batch beautification and export of dataframes to Excel. The output format is similar to Excel's pivot table and has color scales.
1. Support automated modeling by controlling the above functions through AI instruction templates provided by rascpy. (The above functions can also be invoked via traditional APIs, allowing users to programmatically assemble each module for modeling.)
1. Version 2026.12.25 of rascpy adds support for an automated XGBoost modeling workflow: XGBFlow. It automatically performs modeling in the following order:    
        step1. Perform variable screening based on the IV threshold and correlation coefficient threshold set by the user.    
        step2. Call rascpy's built-in high-precision high-dimensional data sampling function (rascpy.Sampling.split_cls) to split the data into a training set and a validation set.    
        step3. Call rascpy's built-in missing value and special value handling function (rascpy.Impute.BCSpecValImpute) to preprocess the data.    
        step4. Call rascpy's built-in target-maximizing XGBoost hyperparameter tuning framework (rascpy.Tree.auto_xgb) to train the XGBoost model.      
        step5. Call rascpy.Report.write_performance to generate a default model report. Users can later customize and modify this report by calling xgbFlow.report.      
    The reason for using a standardized workflow is that this workflow has accumulated a great deal of practical modeling experience and can avoid common modeling errors, all of which may cause inexplicable declines in model performance in actual applications. The advantages of this workflow are:    
        1. Delete variables before splitting the data. A good stratified split should maintain the proportion of target across multiple datasets while also striving to maintain the joint distribution of target and all X across multiple datasets (see the above introduction to high-precision high-dimensional stratified sampling). However, as the number of variables increases, this is actually difficult to achieve because variables affect one another. Therefore, variables should be deleted before splitting the data, which can increase the accuracy of the joint distribution of retained variables and target. This helps improve model stability across datasets.      
        2. First split the data, then use the training set to train the handling of special values and null values for each variable, and then apply the generated preprocessing method to the validation set. Never train the preprocessing method first and apply it to all data before splitting the data. This easily leads to overfitting. Moreover, it is impossible to effectively evaluate the handling methods for special values and null values.  

## resource
[English Documents,Tutorials and Examples (Version = 2026.12.25)](https://github.com/sifuHK/rasc/tree/main/2026.12.25)  
[Chinese Documents, Tutorials, and Examples (version = 2026.12.25)](https://gitee.com/sifuHK/rasc/tree/master/2026.12.25)
## Install
pip install --upgrade rascpy
## Notes
1. In principle, projects generated by any version of rascpy can be loaded and used by newer versions of rascpy. That is, it is feasible to use the latest version of rascpy's ScoreCard.CardFlow.start(load_step) to load a project generated by an older version. However, if you encounter errors after loading, you need to rerun the project with the version of rascpy you are currently using.
1. If your interaction language changes, previous projects must be rerun before they can be loaded again.
1. The default interaction language of rascpy Version=2025.12.16 is inconsistent with the operating system language. If later versions encounter errors when loading projects generated by Version=2025.12.16, you need to rerun the project with the later version instead of directly loading the project generated by Version=2025.12.16.
1. Because one of the main applications of Python is data analysis, a characteristic of languages that support data analysis is the need to keep results in memory persistently, unlike programming languages primarily designed for functional execution, which clear memory upon program completion. Therefore, recommended information will be continuously output to the user's console (e.g., the Jupyter output area, Spyder's console area), which is normal.
1. When uninstalling rascpy, pip may show the following prompt: "Would not remove (might be manually added): lib/site-packages/rascpy/SCF1.py (and SCF2.py)." This message appears because pip uninstall only removes files that have not been modified after installation. The SCF1.py and SCF2.py files record certain runtime information of rascpy so that if an error occurs, these two files can be sent to the author to help troubleshoot the issue. These files do not collect any user modeling data or send any messages, so you can use them with confidence. If you need to uninstall rascpy, you can first run pip uninstall rascpy and then manually delete the SCF1.py and SCF2.py files and rascpy folder. This operation is safe, and you can delete them without worry.
## Bug List
1. When running rascpy, `numpy._core._exceptions._ArrayMemoryError` and `MemoryError` exceptions may sometimes be raised. If these exceptions occur and it has been ruled out that they are caused by excessively large sample sizes, one temporary measure currently available is to increase the disk space (the disk space will be released after the modeling process finishes). Further investigation will be carried out to identify the underlying cause of the large virtual swap memory consumption, and the issue will be resolved to reduce disk usage.

## Version = 2026.12.25 Major Updates
1. Renamed rascpy.Tree.TreeFlow to rascpy.Tree.XGBFlow to better reflect the underlying XGBoost tree-ensemble algorithm.
1. Add a `refit` parameter to `rascpy.Tree.auto_xgb`. If `refit=True`, all candidate models will be retrained once using the `train+vals` dataset, while keeping the hyperparameters unchanged.
1. Improved the documentation and examples.

## Version = 2026.12.8 Major Updates
1. Fixed the exception thrown by auto_xgb due to duplicate passing of random_state caused by a dependency library upgrade.
1. Added rascpy.Tree.TreeFlow. It automatically performs the operations in the following order:
        step1. Call rascpy's built-in high-accuracy high-dimensional data sampling function (rascpy.Sampling.split_cls) to split the data into training and validation sets.
        step2. Call rascpy's built-in missing-value and special-value handling function (rascpy.Impute.BCSpecValImpute) to preprocess the data.
        step3. Call rascpy.Tree.auto_xgb.
        step4. Call rascpy.Report.write_performance to write the model report.
        
## Version = 2026.11.24 Major Updates
1. Adapted to Python 3.15.
1. Compatible with pandas3.
1. Adapted to API differences among different versions of xlsxwriter.
1. Adapted to API differences among different versions of openpyxl.
1. Added `card_to_excel` and `excel_to_card` to `rascpy.ScoreCard` for user convenience. The card generated by rascpy is a dict structure (`dict<str,dataframe>`), which can be easily exported to Excel. However, because combined bins exist, some bins are list structures, so re-importing after export can be somewhat troublesome. Therefore, the `card_to_excel` and `excel_to_card` methods are provided to facilitate exporting and importing scorecards in text form.
1. Added the `rascpy.Tool.load_file` method. When reading files, it can automatically adapt to xlsx, csv, and pkl, and automatically handle UTF-8 or GBK encoding.
1. Added the `rascpy.Filter.corr_filter` method. It filters variables according to the correlation coefficient threshold set by the user and determines whether to delete or retain them based on the order of features in the correlation coefficient matrix; those earlier in the order are retained.
1. Added `rascpy.Bins.spec_combine_by_stats`, which can combine special values based on binning statistics. It is suitable when no special-value combine rules were set during binning and you decide to combine special values after binning but do not want to spend time recalculating; you can directly call this method to quickly modify the binning results.

## Version = 2026.4.2 Major Updates
1. Added an information publishing feature, allowing users to freely publish various types of information (e.g., data product promotions, industry articles and video channels, official accounts, recommendations for books on data and risk control, notifications for offline salon events, corporate recruitment needs, statistical knowledge, etc.). When using rascpy, users will randomly receive one piece of information from their country or region every 60 minutes. If users need to publish information, they can contact the author for review. As long as it does not violate laws or ethical standards, it will be published for free.  
1. When calling rascpy.ScoreCard.get_X_score, a validation check has been added: an exception will be raised if any variable in the card is not provided in X, preventing the issue of missing contributions to the score.
1. Added the rascpy.Index.Profit metric for model evaluation. Profit evaluates the model by setting the profit per sample, data cost, and overall approval rate (or automatically calculating the optimal approval rate).  
1. A bidirectional stepwise regression algorithm with actuarial functionality. It has been upgraded from the testing phase to a commercially deployable stage.
1. When training a model, if measure_index=Profit is specified, the training objective is to derive a model that maximizes profit under the given conditions using the existing samples.Models that support training with the Profit metric: rascpy.StepwiseRegressionSKLearn.LogisticReg. Models planned to support training with the Profit metric in the future: rascpy.Tree.auto_xgb and rascpy.TreeRej.auto_rej_xgb.  
1. You can also automate the construction of a scorecard model aimed at maximizing profitability by setting measure_index=Profit in the instruction file.  
1. In newer versions of pandas, elements of type list are forcibly converted to np.ndarray, causing isinstance(obj, list) to not work as expected. The latest code has been made compatible with this situation.

## Version = 2026.1.19 Major Updates
1. Revise ambiguous wording in the API documentation. 
1. Fixed inconsistent handling of unhandled values for categorical variables across multiple call entry points.
1. When calling rascpy.ScoreCard.get_X_score and rascpy.ScoreCard.get_row_score, timely alerts should be issued for samples that encounter exceptions. This can prevent belated awareness of erroneous data caused by the use of err_handle.
1. The training data contains no None values, resulting in no binning for None. However, other datasets may include None values. In such cases, a warning will be displayed during equal-frequency or optimal binning to prompt the user to handle the issue early. (Suggested solutions: include None values in the training set; set custom bins; or, if no other errors occur and the system can handle it automatically, the issue may be ignored.)

## Version = 2025.12.31 Major Updates
1. Fixed the issue where the default interactive language did not match the operating system language.
1. Fixed an issue where scorecard rejection inference would fail under specific circumstances.
1. Added the ability to set the number of iterations for scorecard rejection inference. Refer to `rej_iter_num` in the "all_instructions_detailed_desc" document.

## Version = 2025.12.16 Major Updates
1. Added a completion progress bar for equal‑frequency binning and optimal binning. It is displayed progress even when multiprocessing is used.
1. Fixed a bug in Report.bfy_df_like_excel_one and Report.bfy_df_like_excel where an error occurred if the color scale contained non‑numeric types.
1. Renamed the input parameters text_lum and red_max in Report.bfy_df_like_excel to default_text_lum and default_red_max, respectively.

## Version = 2025.11.11  Major Updates
1. StepwiseRegressionSKLearn has replaced Reg_Step_Wise_MP as the built-in bidirectional stepwise regression model algorithm in rascpy. StepwiseRegressionSKLearn removes a step from Reg_Step_Wise_MP, saving significant computation time. This step has a very small probability of slightly improving model performance, but consumes a significant amount of runtime. After evaluation, rascpy has decided to remove this step from StepwiseRegressionSKLearn to save computation time. Although Reg_Step_Wise_MP remains, StepwiseRegressionSKLearn is recommended.
1. The bidirectional stepwise regression model algorithm StepwiseRegressionSKLearn complies with the interface specification of sklearn and can be used in pipeline.
1. The operating language automatically switches between Chinese and English.
1. Use Excel pivot tables as a template to beautify all automatically generated reports.
1. Add support for Python 3.14

## Introduction to main modules
### 1.Bins
The optimal split point calculated by Bins is a set of split points that maximizes IV with a mathematical proof.
For categorical variables, including ordered and unordered categories, there is also a set of split points that can be mathematically proven to maximize IV.
Its main functions are:
1. Find the split point that maximizes IV with or without constraints. Five constraint settings are supported: monotonic (automatically determines increasing or decreasing), monotonically decreasing, monotonically increasing, U-shaped (automatically determines convex or concave), and automatically set appropriate constraints (automatically determines monotonically decreasing, monotonically increasing, convex U-shaped, and concave U-shaped).
1. For categorical variables with or without constraints, the global optimal split point can also be found to maximize IV.
1. Use "Minimum difference in event rates between adjacent bins" instead of "Information Gain" or "Chi-Square Gain" to prevent the formation of bins with too small differences. This allows users to intuitively understand the size of the differences between bins. This feature is also supported for categorical variables.
1. Do not replace the minimum value of the first bin with negative infinity, nor the maximum value of the last bin with positive infinity. This ensures that outliers are not masked by extending extreme values to infinity. RASC also provides a comprehensive mechanism to handle online values exceeding modeling boundaries. This resolves the common contradiction between the need to detect outliers as early as possible during data analysis and the need to mask them in online applications to prevent process bottlenecks (while still providing timely alerts).
1. The concept of wildcards is introduced to solve the problem that the online values of categorical variables exceed the modeling value range.
1. Support multi-process parallel computing.
1. Support binning of weighted samples.
1. Support left closed and right open binning.
  
In most cases, users do not need to interact directly with Bins components. However, rascpy is designed to be pluggable, so advanced users can use Bins modules independently, just like any other Python module.
### 2.StepwiseRegressionSKLearn
It is a Python implementation of linear bidirectional stepwise regression and logistic bidirectional stepwise regression, adding the following features compared to traditional bidirectional stepwise regression:  
1. During stepwise variable selection for logistic regression, metrics such as AUC, KS, PROFIT, and LIFT (under development) can be selected as alternatives to AIC and BIC. For certain business scenarios, AUC and KS are more aligned with business needs. For example, in ranking tasks, models built using the KS metric, based on past experience, tend to use fewer variables while maintaining KS performance on the test set without degradation. The PROFIT metric can guide model training based on business profitability.  
1. During stepwise variable selection, it supports using other datasets to compute model evaluation metrics instead of using the modeling dataset. Especially when dealing with large datasets that include a validation set in addition to training and test sets, it is recommended to use the validation set to compute evaluation metrics to guide variable selection. This helps reduce overfitting.  
1. It supports using a subset of data to compute model evaluation metrics to guide variable selection. Example scenario: If a business requires maintaining a certain approval rate of N%, it is sufficient to minimize the bad event rate among the top N% of samples, without involving all samples in the computation. Based on past experience, in appropriate scenarios, variables selected using a subset of data for evaluation metrics tend to be fewer than those selected using all data, while the metrics of interest to the user do not degrade on the test set. This is because the model focuses only on the more easily distinguishable samples at the top, requiring fewer variables to achieve business goals.  
1. It supports setting multiple conditions that variables must simultaneously satisfy to enter the model, integrating variable selection with model diagnostics to avoid repeated modeling due to diagnostic failures. Built-in conditions include P-Value, VIF, correlation coefficient, coefficient sign, and the number of variables entering the model within a group.  
1. It supports specifying variables that must be included in the model. If a mandatory variable conflicts with the conditions in point 4, a well-designed mechanism is in place to resolve it.  
1. The modeling process is output to Excel, recording the reason for each variable's removal and the process details of each stepwise regression round.  
1. It allows users to specify the number of variables that can enter the model from each variable group.  
1. It supports the scikit-learn interface and can be used in scikit-learn pipelines.  
1. It supports using the PROFIT metric to guide the training of logistic regression models. By setting the profit for each sample, the cost per feature, and the approval rate, the total profit of the samples can be calculated, and the model is built by maximizing the total profit. Why use profit to build a model? Consider a simulation example: Suppose there are 100 good users, each bringing in $101 in profit, and 10 bad users, each causing a loss of $10. If a model performs exceptionally well, identifying all 10 bad users at the cost of misclassifying only one good user as bad, the model’s KS is 0.99. However, from the company’s profit perspective, not using the model would result in an additional $1 profit. This example illustrates that metrics at the model level sometimes fail to accurately reflect business-level metrics.

In most cases, users do not need to interact directly with the StepwiseRegressionSKLearn component. However, since rascpy adopts a plug-and-play design, advanced users can use the StepwiseRegressionSKLearn module independently, just like any other Python module.
### 3.Cutter
Perform equal frequency segmentation or segmentation according to specified split points, which has the following enhancements over the built-in segmenters of Python or Pandas:
1. A mathematically provable analytical solution with minimum global error.
1. All split points are derived from the original data. The minimum and maximum values for each interval are derived from the original data. This is different from Python or Pandas built-in splitters, which modify the minimum and maximum values at each end of each group.
1. More humane support for left closed and right open: the last group is right closed.
1. A globally optimal segmentation solution can be given even for extremely skewed data.
1. Support weighted series.
1. Supports user-specified special values. Special values are grouped separately, and users can also combine multiple special values into one group through configuration.
1. Users can specify how to handle None values. If not specified and the sequence contains null values, the null values will be automatically grouped together.
1. When a sequence is split using a specified split point, if the maximum or minimum value of the sequence exceeds the maximum or minimum value of the split point, the maximum and minimum values of the split point will be automatically extended.

It is recommended to try using Cutter to replace the built-in equal frequency segmentation component of Python or Pandas.
### 4. Other modules
There are also other modules that can significantly improve the accuracy and efficiency of data analysis and modeling:
The rascpy.Impute package can handle data with multiple special values and null values (binary classification tasks). This solves the current problem of using Impute to treat special values as None or as normal values, which can result in information loss or render the model meaningless.
1. Provides a high-precision, high-dimensional stratified sampling function. It addresses the current issue where low sampling precision forces a reduction in model performance to minimize the discrepancy between training set metrics and test set metrics.rascpy.Sampling can narrow the gap between training and test set metrics by reducing distribution differences across datasets without compromising model performance.
1. Provides automatic parameter tuning for xgboost. rascpy.Tree.auto_xgb differs from other automatic parameter tuning frameworks in that it can reduce the model variance while maintaining high training set metrics.
1. Support scorecard and xgboost rejection inference.
1. In addition to manually calling the above modules, users can choose to use AI instructions to automatically complete modeling without supervision.
## Usage Tutorial
### Scorecard Development Example
```Python
from rascpy.ScoreCard import CardFlow
if __name__ == '__main__': # Windows must write a main function (but not in jupyter), Linux and MacOS do not need to write a main function
    # Pass in the command file
    scf = CardFlow('./inst.txt')
    # There are 11 steps in total: 1. Read data, 2. Equal frequency binning, 3. Variable pre-filtering, 4. Monotonicity suggestion, 5. Optimal binning, 6. WOE conversion, 7. Variable filtering, 8. Modeling, 9. Generate scorecard, 10. Output model report, 11. Develop rejection inference scorecard
    scf.start(start_step=1,end_step=11)# will automatically give the score card + the score card for rejection inference
    
    # You can stop at any step, as follows:
    scf.start(start_step=1,end_step=10)#No scorecard will be developed for rejection inference
    scf.start(start_step=1,end_step=9)#No model report will be output
        
    # If the results of the run have not been modified, there is no need to run again. As shown below, steps 1-4 that have been run will be automatically loaded (will not be affected by restarting the computer)
    scf.start(start_step=5,end_step=8)
        
    # You can also omit start_step and end_step, abbreviated as:
    scf.start(1,10)
```
After each step of scf.start is completed, a lot of useful intermediate data will be retained. This data will be saved in the work_space specified in inst.txt as pkl. Users can manually load and access this data at any time. It can also be called through the CardFlow object instance. The intermediate results generated after each step is completed are:
- step1: scf.datas
- step2: scf.train_freqbins,scf.freqbins_stat
- step3: scf.fore_col_indices,scf.fore_filtered_cols
- step4: scf.mono_suggests,scf.mono_suggests_eventproba
- step5: scf.train_optbins,scf.optbins_stat
- step6: scf.woes
- step7: scf.col_indices,scf.filtered_cols,scf.filters_middle_data,scf.used_cols
- step8: scf.clf.in_vars,scf.clf.intercept_,scf.clf.coef_,scf.clf.perf,scf.clf.coef,scf.clf.step_proc,scf.clf.del_reasons
- step9: scf.card
- step11:scf.rejInfer.train_freqbins,scf.rejInfer.freqbins_stat,
scf.rejInfer.fore_col_indices,scf.rejInfer.fore_filtered_cols,
scf.rejInfer.mono_suggests,scf.rejInfer.mono_suggests_eventproba,
scf.rejInfer.train_optbins,scf.rejInfer.optbins_stat,scf.rejInfer.woes,
scf.rejInfer.col_indices,scf.rejInfer.filtered_cols,scf.rejInfer.filters_middle_data,scf.rejInfer.used_cols
scf.rejInfer.clf.in_vars,scf.rejInfer.clf.intercept_,scf.rejInfer.clf.coef_,scf.rejInferclf.perf,scf.rejInferclf.coef,scf.rejInfer.clf.step_proc,scf.rejInfer.clf.del_reasons
And store the newly synthesized dataset for rejection inference in scf.datas['rejData']['__synData']  
**load_step**
```Python
# load_step is only loading without execution. If your Python program is closed after execution and needs to be read again, there is no need to run it again. Just load the previous result. Even if the user closes the Python kernel or restarts the computer, the user can easily restore the CardFlow instance and call the intermediate data.
# load_step avoids the trouble of loading pkl to obtain intermediate data. CardFlow instance is equivalent to an intermediate data management container.
# For example: load all steps 5 and before, and then call them through scf.xx
from rascpy.ScoreCard import CardFlow
scf = CardFlow('./inst.txt')
scf.start(load_step = 5)
print(scf.datas)
print(scf.train_optbins)
```
#### Command file example
```txt
[PROJECT INST]
model_name = Test
work_space = ../ws
no_cores = -1

[DATA INST]
model_data_file_path = ../data/model
oot_data_file_path = ../data/oot
reject_data_file_path = ../data/rej
sample_weight_col = sample_weight
default_spec_value = {-1}

[BINS INST]
default_mono=L+
default_distr_min=0.02
default_rate_gain_min=0.001
default_bin_cnt_max = 8
default_spec_distr_min=${default_distr_min}
default_spec_comb_policy = A

[FILTER INST]
filters = {"big_homogeneity":0.99,"small_iv":0.02,"big_ivCoV":0.3,"big_corr":0.8,"big_psi":0.2}
filter_data_names = {"big_homogeneity":"train,test","small_iv":"train,test","big_ivCoV":"train,test","big_corr":"train","big_psi":"train,test"}

[MODEL INST]
measure_index=ks
pvalue_max=0.05
vif_max=2
corr_max=0.7
default_coef_sign = +

[CARD INST]
base_points=600
base_event_rate=0.067
pdo=80

[REPORT INST]
y_stat_group_cols = data_group
show_lift = 5,10,20

[REJECT INFER INST]
reject_train_data_name = rej
only_base_feas = True
```
#### Detailed description of all instructions
[English all_instructions_detailed_desc.txt](https://github.com/sifuHK/rasc/blob/main/2026.12.25/all_instructions_detailed_desc.txt)  
[中文全部指令详细说明.txt](https://gitee.com/sifuHK/rasc/blob/master/2026.12.25/全部指令详细说明.txt)  
### Optimal binning example
In the scorecard development example, rascpy.Bins.OptBin/OptBin_mp is automatically called through CardFlow.
Users can also manually call OptBin/OptBin_mp to build their own modeling solutions.
``` Python
# OptBin_mp is a multi-process version of OptBin
from rascpy.Bins import OptBin,OptBin_mp
# Main parameter description
# mono: Specifies the monotonicity constraint for each variable, such as: L+ is linearly increasing, U is automatically selected from positive U or negative U, and A is automatically selected from L+, L-, Uu, and Un based on the data. For the value range, see [BINS INST]:mono in "Detailed Description of All Instructions".
# default_mono: Default monotonicity constraint for variables not set in mono
# distr_min: Specify the minimum bin ratio of normal values except special values for each variable
# default_distr_min: If the variable is not configured in distr_min, the default minimum binning ratio of the normal value
# spec_value: specifies the special value of each variable. For the rules of writing special values, see [DATA INST]:spec_value in "Detailed description of all instructions".
# default_spec_value: The default special value of the variable that does not appear in spec_value. When the special value you configured does not exist in a certain variable, the special value configuration will be automatically ignored. This command is very convenient to use when there is a global unified special value in the data.
# spec_distr_min: The minimum percentage of each special value for each variable (when the type is a double-nested dict) or the minimum percentage of all special values for the variable (when the type is a single-layer dict). If the percentage of special values in a variable is too small, the special values are merged using the merging strategy specified by spec_comb_policy. The purpose of special value merging is to reduce abnormal results caused by special values with too small a percentage.
# default_spec_distr_min: If the variable is not in spec_distr_min, the default minimum proportion of special values under the variable. The value can be a dict (to configure the default minimum proportion for each special value separately) or a number (all special values use the same default proportion)
# spec_comb_policy: Specifies the merging rule for special values for each variable. When the proportion of the special value is less than the threshold specified by spec_distr_min, the merging rule is used. For the value range, see [BINS INST]:spec_comb_policy in "Detailed Description of All Instructions".
# default_spec_comb_policy: If the variable is not configured in spec_comb_policy, the default special value merging rule is used. If the variable has no special value, this parameter is automatically ignored.
# order_cate_vars: Specifies the ordered categorical variables in the data and gives the order of each category. ** represents a wildcard character; all unconfigured categories are merged into the wildcard character. Wildcards are well-suited for variables with long-tail distributions. If the order of a variable is set to None, lexicographic order is used.
# unorder_cate_vars: Specifies the unordered categorical variables in the data. Unordered categories will be sorted according to the event rate. Each variable corresponds to a float: if the proportion of the category is less than the threshold, it will be merged into the wildcard category. The corresponding value of the variable is None: no limit on the proportion (may cause large fluctuations)
# no_wild_treat: When a categorical variable does not have a wildcard and an uncovered category appears in the data set, the category is handled. For the value range, see [CATE DATA INST]: no_wild_treat in "Detailed Description of All Instructions".
# default_no_wild_treat: If there is no variable configured in no_wild_treat, the default handling method for this category will be used if an uncovered category occurs.
# cust_bins: User manually bins the variable
# cores: The number of CPU cores used by multiple processes. None: All cores int: When it is greater than 1, it specifies the number of cores to be used. When it is less than 0, it specifies the number of cores reserved for the system, that is, all cores minus the specified number of cores. When it is equal to 1, it turns off multiple processes and uses a single process, which is equivalent to calling OptBin
if __name__ == '__main__':# Windows must write the main function, Linux and MacOS do not need to write the main function
    optBins = OptBin_mp(X_dats,y_dats,mono={'x1':'L+','x2':'U'},default_mono='A',
                        distr_min={'x1':0.05},default_distr_min=0.02,default_rate_gain_min=0.001,
                        bin_cnt_max={'x2':5},default_bin_cnt_max=8,
                        spec_value={'x1':['{-999,-888}','{-1000,None}']}, default_spec_value=['{-999,-888}','{-1000}'],
                        spec_distr_min={'x1':{'{-1000,None}':0.01,'{-999,-888}':0.05},'x2':0.01},default_spec_distr_min=0.02,
                        spec_comb_policy={'x2':'F','x3':'L'},default_spec_comb_policy='A',
                        order_cate_vars={'x7':['v3','v1','v2'],'x8':['v5','**','v4'],'x9':None},
                        unorder_cate_vars={"x10":0.01,"x11":None},no_wild_treat={'x10':'H','x11':'m'},default_no_wild_treat='M',
                        cust_bins={'x4':['[1.0,4.0)','[4.0,9.0)','[9.0,9.0]','{-997}','{-999,-888}','{-1000,None}']},cores=-1)
```
### Bidirectional stepwise logistic regression example
In the scorecard development example, rascpy.StepwiseRegressionSKLearn.LogisticReg is automatically called through CardFlow.
Users can also manually call LogisticReg to build their own modeling solutions.
``` Python
from rascpy.StepwiseRegressionSKLearn import LogisticReg
# Generate data: There are 10 variables in total, of which the first 4 are useful variables, the middle 2 are redundant variables (there is collinearity with the first 4 variables), and the last 4 are useless variables. Add appropriate noise
X, y = make_classification(n_samples=10000,n_features=10,n_informative=4,n_redundant=2,shuffle=False,random_state=random_state,class_sep=2)
# Convert X to a DataFrame and modify the column names to match the variable effects. rascpy.StepwiseRegressionSKLearn.LogisticReg can only accept DataFrame as X
X = pd.DataFrame(X,columns=['informative_1','informative_2','informative_3','informative_4','redundant_1','redundant_2','useless_1','useless_2','useless_3','useless_4'])
# Convert y to Series. rascpy.StepwiseRegressionSKLearn.LogisticReg can only accept Series as y
y=pd.Series(y).loc[X.index]
# Main parameter description
# measure: A metric used to determine whether a parameter should be entered into the model. It supports aic, bic, roc_auc, ks, and other indicators.
# pvalue_max: The pvalue of all model variables cannot exceed this value. rasc has designed a complex and reasonable mechanism to ensure that the pvalue of all model variables is not greater than this value.
# vif_max: The vif of all input variables cannot exceed this value. rasc has designed a complex and reasonable mechanism to ensure that the vif of all input variables is not greater than this value.
# corr_max: The pairwise correlation coefficients of all model variables cannot exceed this value. rasc has designed a complex and reasonable mechanism to ensure that the pairwise correlation coefficients of all model variables are not greater than this value.
# iter_num: number of rounds of stepwise regression
# results_save: Output the model effect, information related to the model coefficients, reasons for deleting variables, and details of each round of stepwise regression to an Excel table
# Main attributes:
# Important attributes generated after calling fit
# lr.in_vars: all variables entered into the model
# lr.coef_: coefficients of the model
# lr.intercept_: intercept term of the model
# lr.perf: Summary of model performance
# lr.coef: Detailed summary of model coefficients
# lr.del_reasons: the reason for deletion of each deleted variable
# lr.step_proc: Details of each round of stepwise regression
if __name__ == '__main__':# Windows must write the main function, Linux and MacOS do not need to write the main function
    lr  =  LogisticReg(measure='roc_auc',pvalue_max=0.05,vif_max=3,corr_max=0.8,results_save = 'test_logit.xlsx')
    lr  = lr.fit(X,y)
    hat = lr.predict_proba(X)
    
# Other important parameters
# user_save_cols: variables that users are forced to enter into the model. A complex and reasonable mechanism is designed to handle conflicts between user_save_cols and commands such as pvalue_max, vif_max, and corr_max.
# coef_sign: dict, used to specify the coefficient sign of each variable
# default_coef_sign: When a variable is not in coef_sign, the default value of the variable symbol constraint
# cnt_in_group: Set the maximum number of variables allowed to be entered into each variable group
# default_cnt_in_group: If a variable group is not set in cnt_group, the default maximum number of variables allowed to be entered into the module
```
### XGB automatic parameter search example
``` Python
from rascpy.Tree import auto_xgb
# Parameter description
# cands_num: auto_xgb will give a score to each hyperparameter tried during automatic parameter search. The higher the score, the more recommended the model trained with the hyperparameter is. Then the scores are sorted from high to low, and the models with the top cands_num scores are returned.
# In actual use, the model with the highest score (i.e. clf_cands[0]) is the best model in most cases. However, users can still select their favorite model from the candidate models clf_cands[n] according to their preferences.
# cost_time: The running time of auto_xgb. Because the essence of parameter search is a combinatorial explosion, the goal of any algorithm is to find the most likely optimal set of hyperparameters within a limited time. Therefore, the longer cost_time is, the more likely it is to find the optimal set of hyperparameters.
# However, in actual use, the author has found that setting cost_time to 3-5 minutes has yielded the optimal model for most cases. Setting it longer generally fails to yield a higher-scoring model. If the user is dissatisfied with the model, they can try increasing cost_time, but increasing it to more than 8 minutes is not recommended and will likely be ineffective.
# If the user is not satisfied with the bias or variance of the model, the best way is not to increase cost_time, but to try using a more accurate sampling method, such as rascpy.Impute.BCSpecValImpute
# Return value description
# perf_cands: list. Metrics of all candidate models. Each metric contains three pieces of information: train_ks(train_auc), val_ks(val_auc), |train - val| (the absolute value of the difference between the training set and the validation set)
# params_cands: list. Hyperparameters of all candidate models
# clf_cands: list. All candidate models
# vars_cands: list. All candidate model input variables
# Note: The indexes of these 4 return values are relative. If the user decides to use the clf_cands[0] model, he can view the model's metrics through perf_cands[0], the model's hyperparameters through params_cands[0], and the model's input variables through vars_cands[0].
perf_cands,params_cands,clf_cands,vars_cands = auto_xgb(train_X,train_y,val_X,val_y,metric='ks',cost_time=60*5,cands_num=5)
proba_hat = clf_cands[0].predict_proba(X)[:,1]#The columns of X need to completely correspond to the columns during training. Even if a column is not entered into the model, it must be passed into the predict_proba method.
# When making predictions, you can also try to use the more convenient predict_proba
from rascpy.Tool import predict_proba
proba_hat = predict_proba(clf_cands[0],X[vars_cands[0]],decimals=4)#Only the variables to be input into the model need to be passed in, which is very convenient for online systems. And the returned proba_hat is a Series with the same row index as X.
```
### XGBFlow Usage Example
``` python 
from rascpy.Tree import XGBFlow
from rascpy.Tool import predict_proba
import pandas as pd
# Download https://gitee.com/sifuHK/rasc/blob/master/Data/dat.xlsx
# Model training
xf = XGBFlow('../../Data/dat.xlsx', y_name='y', test_size=0.3,iv_filter_min_thv=0.02,corr_filter_max_thv=0.85,metric='auc',refit=True,cores=10)
# Model usage
new_data = pd.read_csv('some_new_data.csv')
# Use xf.svi.transform to transform special values and missing values in the new data
new_X = xf.svi.transform(new_data)
# Use the 2nd candidate model; each candidate model is a native XGBoost model
ori_xgb = xf.clf_cands[1]
hat = predict_proba(ori_xgb,new_X)
# Use the 2nd candidate model and generate another report after adding new_data
xf.report(cands_num=1,Dnew_dats={'new':new_data},prob2score=True)
#View detailed information about the candidate models.
xf.show_candModels()
```
### Impute Example
BCSpecValImpute can be used to handle special values and missing values in data for binary classification problems. It can handle special values and missing values for continuous, unordered categorical, and ordered categorical variables.
BCSpecValImpute can simultaneously fill in empty values and transform special values.
If the data contains both null values and special values, most models cannot handle them well (in a business-friendly way). We recommend using rascpy.Impute.BCSpecValImpute to preprocess the data before training it in a binary classification model.
``` Python
from rascpy.Impute import BCSpecValImpute
# Main parameter description
# spec_value: specifies the special value of each variable. For the rules of writing special values, see [DATA INST]:spec_value in "Detailed description of all instructions".
# default_spec_value: The default special value of the variable that does not appear in spec_value. When the special value you configured does not exist in a certain variable, the configuration of the special value will be automatically ignored. This command is very convenient to use when there is a global unified special value in the data.
# order_cate_vars: Specifies the ordered categorical variables in the data and gives the order of each category. ** represents a wildcard character; all unconfigured categories are merged into the wildcard character. Wildcards are well-suited for variables with long-tail distributions. If the order of a variable is set to None, lexicographic order is used.
# unorder_cate_vars: Specifies the unordered categorical variables in the data. Unordered categories will be sorted according to the event rate. If the value is float, if the proportion of the category is less than the threshold, it will be merged into the wildcard category. If the value is None, there is no limit on the proportion (which may cause large fluctuations)
# impute_None: Whether to fill in null values. Because some models can automatically handle null values, if you use such a model later, you can ignore null values when filling, and only need to handle special values. (Almost all models cannot directly handle data with both null values and special values)
bcsvi = BCSpecValImpute(spec_value={'x1':['{-999,-888}','{-1000,None}']
        ,'x11':['{unknow}']},default_spec_value=['{-999}','{-1000}'],
        order_cate_vars={'x8':['v5','**','v4'],'x9':None},
        unorder_cate_vars={"x10":0.01,"x11":None},impute_None=True,cores=None)
bcsvi.fit(trainX,trainy,weight=None) # weight=None can be omitted
trainX = bcsvi.transform(trainX)
# trainX = bcsvi.fit_transform(trainX,trainy)
testX = bcsvi.transform(testX)
    
#View the specific filling rules:
print(bcsvi.impute_values)
#Output format: {'x1':{-999:2,-888:1,-1000:0,None:0},'x2':{-999:1,-1000:0},'x8':{None:'D'},'x11':{'unknow':'A'}}}
#From the results, we can see that the special value -999 of the numeric variable x1 is filled with 2, and the empty value is filled with 0, etc. The special value 'unknow' of the categorical variable x11 is filled with A
#If the key corresponding to a variable name is not found in the first-level dict, it means that the variable has no special value in the training set and does not need to be filled. (However, it is necessary to avoid the situation where special values exist in other datasets)
```
### High-dimensional stratified sampling example
rascpy.Sampling.split_cls provides a high-precision, high-dimensional stratified sampling function.

The stratified sampling built into machine learning is relatively simple, as it only performs stratification based on the target variable. This can lead to a situation where, after certain variables in the training and test sets are discretized into equal-frequency bins using the same nodes, the event rate of the target differs significantly between the two datasets. As a result, it becomes difficult to minimize the discrepancy in metrics between the training and validation sets during modeling. Without high-precision, high-dimensional stratified sampling, the only way to address this is to reduce model performance in order to increase model generalization. Another phenomenon is that after binning, the binning results for the training and validation sets show considerable differences, reflected in a substantial gap in Information Value (IV). The stratified sampling method provided by rascpy.Sampling.split_cls has been tested and shown to significantly alleviate this issue. It reduces the distribution differences between the split datasets without compromising model performance on the training set or the IV of the binned variables, thereby narrowing the performance gap between the training and validation sets. (Excessive performance differences of a model across different datasets are often caused by inconsistencies in high-dimensional joint distributions; however, due to the limitations of sampling precision, this is often treated as overfitting.)

The most important criterion for evaluating the effectiveness of a high-dimensional stratified sampling algorithm is whether the joint distribution of each individual variable and the target remains consistent across all split datasets—that is, the datasets satisfy the assumption of identical distribution. If the data itself needs to be further divided into multiple cross-groups, then it is also required that the joint distribution of each individual variable and the target remains consistent within each cross-group across all split datasets.

rascpy.Sampling.split_cls is specifically designed for high-precision sampling in binary classification problems. Compared with multiple sampling algorithms, whether the data contains grouping (or cross-grouping) or not, it consistently performs well in maintaining the consistency of joint distributions across the split datasets.
``` Python
from rascpy.Sampling import split_cls
# Main parameter description
# dat:dataframe dataset
# y:y column name of the label
# test_size: sampling ratio
# w: column name of weight
# groups: data grouping fields
train,test = split_cls(dat,y='y',test_size=0.3,w='weight',groups=['c1','c2'],random_state=0)
dat_train = dat.loc[train.index]
dat_test = dat.loc[test.index]
```
### Scorecard Rejection Inference Model example
There are three methods for developing scorecard rejection inference models. Users can choose any method based on their own situation.
Method 1: Complete the normal scorecard and rejection inference scorecard simultaneously. Suitable for developing scorecards from scratch
``` Python
from rascpy.ScoreCard import CardFlow
if __name__ == '__main__':# Windows must write the main function, Linux and MacOS do not need to write the main function
    # Pass in the command file
    scf = CardFlow('./inst.txt')
    scf.start(start_step=1,end_step=11)# will automatically generate standard scorecards and rejection inference scorecards
```
Method 2: Complete the standard scorecard first, then generate the rejection inference scorecard. This is suitable for those who have already generated the standard scorecard with rascpy and need to generate a rejection inference scorecard.
``` Python
from rascpy.ScoreCard import CardFlow
if __name__ == '__main__':
    # Pass in the command file
    scf = CardFlow('./inst.txt')
    scf.start(start_step=11,end_step=11)#If you have already run step 1 to step 10, you can set both start_step and end_step to 11 to generate a rejection inference scorecard.
```
Method 3: Directly call the CardRej module. This is suitable for those who have developed a scorecard using other python packages and then use rascpy to generate a rejection inference scorecard.
``` Python
from rascpy.ScoreCardRej import CardRej
if __name__ == '__main__':
    # Main parameter description
    # init_clf: unbiased logistic regression model
    # init_optbins_stat_train: Unbiased bin statistics. Format: {'x1':pd.DataFrame(columns=['bin','woe'])}
    # datas: data passed in by the user. Format example: {'rejData':{'rej':pd.DataFrame(),'otherRej':pd.DataFrame()},'ootData':{'oot1':pd.DataFrame(),'oot2':pd.DataFrame()}}
    # inst_file: Instruction file. The instructions are the same as those in the 'Scorecard Development Example'. See "Detailed Instructions for All Instructions". If datas is empty, all data files under [DATA INST]:xx_data_file_path in the inst_file file will be automatically loaded. If datas is not empty, the configuration of [DATA INST]:xx_data_file_path will be ignored.
    cr = CardRej(init_clf,init_optbins_stat_train,datas=None,inst_file='inst.txt')
    cr.start()
```
Refer to the intermediate data generated by the rejection inference in step 11 of the "Scorecard Development Example". The intermediate data is called by scf.rejInfer.xx in Method 1 and Method 2, and by cr.xx in Method 3.
### Tree Rejection Inference Model 
``` Python
from rascpy.TreeRej import auto_rej_xgb
# Main parameter description
# xx_w: weight of the corresponding dataset
# metric: two options, ks or auc
# Return value description
# not_rej_clf: non-rejection inference xgb model
# rej_clf: reject the inferred xgb model
# syn_train: synthetic data used to train the final round of rejection inference model
# syn_val: synthetic data used to validate the final round of rejection inference model
not_rej_clf,rej_clf,syn_train,syn_val = auto_rej_xgb(train_X,train_y,val_X,val_y,rej_train_X,rej_val_X,train_w=None,val_w=None,rej_train_w=None,rej_val_w=None,metric='auc')
```
###  Report Beautification example
Beautify a single DataFrame (Series) and export it to Excel.
``` python  
df1 = pd.DataFrame(np.random.randn(10, 4), columns=['A1', 'B1', 'C1', 'D1'])
df1['SCORE_BIN']=['[0,100)','[100,200)','[200,300)','[300,400)','[400,500)','[500,600)','[600,700)','[700,800)','[800,900)','[900,1000]']
r,c = bfy_df_like_excel_one(df1,'df1.xlsx',title=['DF1','any'],percent_cols=df1.columns,color_gradient_sep=True,text_lum=0,row_num=2,col_num=2)#
print(r,c)

``` 
Beautify multiple DataFrames (Series) and export them to the same Excel sheet with proper layout.
``` Python
from rascpy.Report import bfy_df_like_excel
df_grid=[]
df_rows1=[]#put a df outputted to 1 row in this list
df_rows2=[]#put a df outputted to 2 row in this list
df_rows3=[]#put a df outputted to 3 row in this list
df_rows4=[]#put a df outputted to 4 row in this list
#Note: The row here is not the concept of "row" in Excel
df_grid.append(df_rows1)
df_grid.append(df_rows2)
df_grid.append(df_rows3)
df_grid.append(df_rows4)

df1 = pd.DataFrame(np.random.randn(10, 4), columns=['A1', 'B1', 'C1', 'D1'])
df1['SCORE_BIN']=['[0,100)','[100,200)','[200,300)','[300,400)','[400,500)','[500,600)','[600,700)','[700,800)','[800,900)','[900,1000]'
#Output df1 to the first table in the first row
df_rows1.append({'df':df1[['SCORE_BIN','A1', 'B1', 'C1', 'D1']],'title':['notAnum'],'percent_cols':df1.columns,'color_gradient_sep':True})

df2 = pd.DataFrame(np.random.randn(2, 4), columns=['A2', 'B2', 'C2', 'D2'])

#Output df2 to the second table in row 1
df_rows1.append({'df':df2,'color_gradient_cols':['A2','C2'],'title':['percent for BC','gradient_color for AC'],'percent_cols':['B2','C2']})

df3 = pd.DataFrame(np.random.randn(15, 4), columns=['A3', 'B3', 'C3', 'D3'])
#Output df3 to the first table in the second row
df_rows2.append({'df':df3,'color_gradient_cols':['B3'],'title':['red_max==True'],'red_max':True})

df4 = pd.DataFrame(np.random.randn(4, 5), columns=['A4', 'B4', 'C4', 'D4', 'E4'])
#Output df4 to the second table in the second row
df_rows2.append({'df':df4,'color_gradient_sep':False,'text_lum':0.4,'title':['text_lum=0.4']})

df5 = pd.DataFrame(np.random.randn(10, 15), columns=map(lambda x:'Col_%d'%x,range(1,16)))
#Output df5 to the first table in the third row
df_rows3.append({'df':df5,'color_gradient_sep':True,'title':['not_align']})

df6 = pd.DataFrame({'A6':[1,2,3,4,None],'B6':[0.1,1.2,100.5,7.4,1]})
#Output df6 to the first table in row 4
df_rows4.append({'df':df6,'color_gradient_sep':True,'percent_cols':['A6']})

df7 = pd.DataFrame({'A7':[1,2,3,4],'B7':[0.1,1.2,100.5,7.4]})
#Output df7 to the second table in row 4
df_rows4.append({'df':df7,'not_color_gradient_cols':df7.columns,'title':['ALL not_color_gradient']})

#Two output methods, choose one according to actual needs
r,c = bfy_df_like_excel(df_grid,'pivot.xlsx',sheet_name='demo',default_red_max=False,row_num=4,col_num=4,row_gap=2,col_gap=2,align=True,ex_align=[2])
# or
with pd.ExcelWriter('pivot.xlsx') as writer:
    r,c = bfy_df_like_excel(df_grid,writer,sheet_name='demo',default_red_max=False,row_num=4,col_num=4,row_gap=2,col_gap=2)
print(r,c)
```
### Correlation Filtering Example
``` Python
import pandas as pd
df = pd.read_csv('dat.csv')
# Sort df.columns according to your business needs, for example by metrics such as variance or IV. If two features are highly correlated, keep the feature ranked earlier and remove the feature ranked later.
df_corr = df.corr()
#filtered_corr_cols are the features that were filtered out
filtered_corr_cols=corr_filter(df_corr,0.9)
```
## Multi-language switching
1. Automatic switching: rascpy will automatically switch based on the operating system's language.
1. Currently, Chinese and English are supported. Users can extend their own languages and switch manually.
1. Manual Permanent Switching: To manually switch, modify the xx/Lib/site-packages/rascpy/__init__.py file, where xx is the installation location of Python. Refer to the comments in __init__.py for the switching method.
## Contact Information
Email: scoreconflow@gmail.com  
Email:scoreconflow@foxmail.com  
WeChat:SCF_04