"""Run in the original training environment after setup_nltk.py."""
from src.preprocessing import preprocess, clean_text
from src.inference import REPS, artifact, predict_preprocessed, patterns, pairwise, contributions
from src.demo_emails import DEMOS
import numpy as np

def main():
    assert clean_text('HELLO <b>World</b> https://example.org a@example.org!')=='hello world'
    a=preprocess(*DEMOS['Lottery prize']); b=preprocess(*DEMOS['Normal business']); unknown=preprocess(*DEMOS['Unknown vocabulary'])
    for r in REPS:
        for trace in (a,b,unknown):
            result=predict_preprocessed(trace[r],r); print(r,result['prediction'],result['nnz'])
            assert result['dimensions']==10000
            if result['nnz']:
                assert len(result['neighbors'])==result['k']
                assert np.all((result['neighbors']['Cosine similarity']>=0)&(result['neighbors']['Cosine similarity']<=1))
        vec,x,s,valid=pairwise([a[r],b[r]],r)
        assert np.allclose(s,s.T,equal_nan=True)
        if all(valid): assert np.isclose(contributions(vec,x,0,1).Contribution.sum(),s[0,1])
        if valid[0]: assert np.isclose(s[0,0],1)
        p=patterns(a[r],r)
        if p is not None: assert len(p[0])==3
    print('PASS — preprocessing, three classifiers, neighbors, all similarity representations and cluster matching.')
if __name__=='__main__': main()
