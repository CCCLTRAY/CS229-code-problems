import numpy as np
import util

from p01b_logreg1 import LogisticRegression

WILDCARD = 'X'
R = 0.1

def main(train_path, valid_path, save_path):

    path= save_path.replace(WILDCARD, 'weighted')

    x_train, y_train= util. load_dataset( train_path, add_intercept=True)
    x_eval, y_eval= util.load_dataset(valid_path, add_intercept=True)

    model= LogisticRegression(eps=1e-8)
    kappa=10
    weights = np.ones_like(y_train, dtype=float)
    
    weights[y_train == 1] = kappa
    model = LogisticRegression(eps=1e-8)
    model.fit(x_train,y_train,weights=weights)

    y_prob=  model. predict(x_eval)
    y_pred=  (y_prob>0.5).astype(int)

    def TP( y_real, y_pred):
        return np.sum(y_real * y_pred)
    def TN( y_real, y_pred):
        return np.sum((1-y_real) * (1-y_pred))
    def FP( y_real, y_pred):
        return np.sum((1-y_real) * y_pred)
    def FN( y_real, y_pred):
        return np.sum(y_real * (1-y_pred))
    
    Tp = TP(y_eval, y_pred); Tn = TN(y_eval, y_pred); Fp = FP(y_eval, y_pred); Fn = FN(y_eval, y_pred)
    
    A, A_1, A_2 = (Tp+Tn) / (Tp+Tn+Fp+Fn), Tp/(Tp+Fn), Tn/(Tn+Fp)
    A_average= (A_1+A_2) *0.5

    print('Accuracy is: ', A)
    print('Positive Accuracy is: {}. Negative accuracy is {}.'.format(A_1, A_2))
    print('Balanced Accuracy is: ', A_average)
    
    util.plot(x_eval, y_eval, model.theta, path.replace('txt','jpg'))
    np.savetxt(path, y_prob)



if __name__ == '__main__':
    main(train_path='train.csv',
        valid_path='validation.csv',
        save_path='imbalanced_X_pred.txt')
