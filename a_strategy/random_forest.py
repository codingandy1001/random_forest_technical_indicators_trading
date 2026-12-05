from reporter import *

from sklearn.model_selection import cross_val_score, TimeSeriesSplit
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV

from sklearn.ensemble import RandomForestClassifier
from joblib import dump, load


class PurgedTimeSeriesSplit:
    def __init__(self, n_splits, dates, label_end_dates):
        self.n_splits = n_splits
        self.dates = dates.reset_index(drop=True)
        self.label_end_dates = label_end_dates.reset_index(drop=True)

    def split(self, X, y=None, groups=None):
        chronological_split = TimeSeriesSplit(n_splits=self.n_splits)
        for train_indices, test_indices in chronological_split.split(X):
            validation_start = self.dates.iloc[test_indices[0]]
            train_label_ends = self.label_end_dates.iloc[train_indices]
            purged_train_indices = train_indices[
                (train_label_ends < validation_start).to_numpy()
            ]
            if len(purged_train_indices) == 0:
                raise ValueError(
                    "No training samples remain after purging labels that overlap "
                    "the validation period."
                )
            yield purged_train_indices, test_indices

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits


class RandomForest(Report):
    
    def __init__(self,	name = None,
                        train_data = None,
                        test_data = None,
                        k = 5,
                        num_top_features = 10,
                        should_validate = True,
                        should_cross_val = True,
                        cv_gap = 0):
        
        super(RandomForest, self).__init__(name)
        
        # Setting the model parameters
        self.num_top_features = num_top_features
        self.k = k
        self.should_validate = should_validate
        self.should_cross_val = should_cross_val
        self.cv_gap = cv_gap
        self.dates_train = train_data['Date'] if 'Date' in train_data.columns else train_data.index
        self.dates_test = test_data['Date'] if 'Date' in test_data.columns else test_data.index
        self.label_end_dates = train_data['label_end_date']
        execution_columns = [
            'execution_date',
            'execution_open',
            'execution_high',
            'execution_low',
            'execution_close',
        ]
        self.execution_data = test_data[execution_columns]
        outcome_columns = [
            'symbol',
            'return',
            'long_return',
            'short_return',
            'Target',
            'label_end_date',
            'Date',
            *execution_columns,
        ]
        self.X_train = train_data.drop(columns=outcome_columns, errors='ignore')
        self.Y_train = train_data['Target']
        self.X_test = test_data.drop(columns=outcome_columns, errors='ignore')
        self.Y_test = test_data['Target']


    def initialize(self, n_estimators=10000,
    					max_depth=None,
    					min_samples_split=2,
    					min_samples_leaf=1, 
                  		max_features='sqrt',
                  		bootstrap=True,
                  		n_jobs=-1,
                  		verbose=1,
                  		should_cross_val = True):

    
        self.n_estimators = n_estimators
        self.bootstrap = bootstrap
        self.max_depth = max_depth
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.should_cross_val = should_cross_val
        self.n_jobs = n_jobs
        self.verbose = verbose

        # Initializing the model
        self.model = RandomForestClassifier(n_estimators=self.n_estimators,
        			max_depth=self.max_depth,
        			min_samples_split=self.min_samples_split,
        			min_samples_leaf=self.min_samples_leaf,
                    max_features=self.max_features,
                    bootstrap=self.bootstrap,
                    n_jobs=self.n_jobs,
                    verbose=self.verbose)
    
    @timeit
    def fit(self):
        
        # Logging the initialization of the fitting
        self.log.info(f'--- Random Forest with {self.n_estimators} estimators is about to fit')
         
        self.model.fit(self.X_train, self.Y_train)
        print (f"Random Forest is fitted")

           
        # Attempting cross validation
        if self.should_cross_val and self.should_validate:
            time_series_cv = PurgedTimeSeriesSplit(
                self.k,
                self.dates_train,
                self.label_end_dates,
            )
            scores = cross_val_score(self.model, self.X_train, self.Y_train, cv=time_series_cv, verbose=0)
            self.log.info(f"---- Cross validation with {self.k} groups----\n\nThe results on each split" + str(scores)+"\n")
            self.log.info(f"The average of the cross validation is {np.mean(scores):.2f}\n")
            
            print (f"Cross validation is done for Random Forest. Score: {np.mean(scores):.2f}")
    
        self.evaluate_classification(self.Y_train, self.model.predict(self.X_train), self.dates_train, 'RF-OnTrain')
        self.evaluate_classification(self.Y_test, self.model.predict(self.X_test), self.dates_test, 'RF-OnTest')
        
        predictions = pd.Series(self.model.predict(self.X_test), index=self.X_test.index)
        signal = self.trade(predictions)
        df = pd.concat(
            [self.X_test, self.Y_test, signal, self.execution_data],
            axis=1,
            join='inner',
        )
        df.index = pd.Index(self.dates_test, name='Date')
        return df

        
        # Plotting the feature importances Importances
        # feature_importances_ = {}
        # for i in range(len(self.model.feature_importances_)):
        #     feature_importances_[self.X_test.columns[i]] = self.model.feature_importances_[i]
        # self.report_feature_importance(feature_importances_, self.num_top_features, label = 'RF')
        
    @timeit
    def tune(self, grid=None,
                                should_random_search = False,
                                n_iter = 10):
            
        self.log.info(f'------ Random Forest is going to be Tunneds -----')
        if grid is None:
            grid = {
                'n_estimators': [100, 200],
                'max_features': ['sqrt'],
                'max_depth': [3, 6],
                'min_samples_split': [10, 20],
                'min_samples_leaf': [5, 10],
                'bootstrap': [True],
            }

        time_series_cv = PurgedTimeSeriesSplit(
            self.k,
            self.dates_train,
            self.label_end_dates,
        )
        if should_random_search:
            searched_model = RandomizedSearchCV(
                estimator=self.model,
                param_distributions=grid,
                n_iter=n_iter,
                cv=time_series_cv,
                verbose=2,
                n_jobs=self.n_jobs,
                scoring='accuracy',
                refit=False,
            )
        else:
            searched_model = GridSearchCV(
                estimator=self.model,
                param_grid=grid,
                cv=time_series_cv,
                verbose=2,
                n_jobs=self.n_jobs,
                scoring='accuracy',
                refit=False,
            )


        searched_model.fit(self.X_train, self.Y_train)
        self.model.set_params(**searched_model.best_params_)
        
        self.log.info(f"\n\nBest params:\n{pprint.pformat(searched_model.best_params_)}\n")
        self.log.info(f"\n\nBest time-series CV accuracy: {searched_model.best_score_:0.4f}\n\n")
        print(f"Best time-series CV accuracy: {searched_model.best_score_:0.4f}")
        return searched_model.best_params_

    def save(self):
    	dump(self.model, self.directory + f"/RF.pkl")


        