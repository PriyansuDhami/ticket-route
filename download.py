from pathlib import Path
from sklearn.datasets import fetch_20newsgroups
from train import CATEGORIES

if __name__=='__main__':
    for subset in ['train','test']:
        x=fetch_20newsgroups(subset=subset,categories=CATEGORIES,remove=('headers','footers','quotes'),data_home=Path(__file__).parent/'data/raw')
        print(subset,len(x.data))
