namespace TransformerMiniByCsharp
{
    public class SingleHeadAttention
    {
        public Tensor Wq { get; set; }
        public Tensor Wk { get; set; }
        public Tensor Wv { get; set; }
        public Tensor Wo { get; set; }
        private int _dModel ;
        public Tensor? LastWeights { get; private set; }

        public SingleHeadAttention(int dModel, Random rng)
        {
            _dModel = dModel;
            Wq = Tensor.Random(dModel, dModel, rng, 1.0 / Math.Sqrt(dModel));
            Wk = Tensor.Random(dModel, dModel, rng, 1.0 / Math.Sqrt(dModel));
            Wv = Tensor.Random(dModel, dModel, rng, 1.0 / Math.Sqrt(dModel));
            Wo = Tensor.Random(dModel, dModel, rng, 1.0 / Math.Sqrt(dModel));
        }

        public List<Tensor> Parameters() => [Wq,Wk,Wv,Wo];
        public Tensor Forward(Tensor x) 
        {
            var q = x.MatMul(Wq);
            var k = x.MatMul(Wk);
            var v = x.MatMul(Wv);
            var scores = q.MatMul(k.Transpose()).Scale(1.0 / Math.Sqrt(_dModel));
            var weights = scores.CausalSoftmax();
            LastWeights = weights;
            return weights.MatMul(v).MatMul(Wo);
        }
    }
}
