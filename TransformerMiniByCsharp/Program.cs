
using TransformerMiniByCsharp;

//var tokenizer = new CharTokenizer("Hello, World!");

//if(tokenizer.Detokenize(tokenizer.Tokenize("Hello")) == "Hello")
//{
//    Console.WriteLine("Tokenization and detokenization are consistent.");
//}
//else
//{
//    Console.WriteLine("Inconsistency found between tokenization and detokenization.");
//}

//test 
var embeddingTable = new Tensor(5, 3, [3,-2,3.1,1.2,4.2,-2.2,2,6,-1.4,5,4,2,6,-0.3,0.6], []);
var bias = new Tensor(1, 3, [0.5, -0.5, 1.0], []);
var weight = new Tensor(3, 2, [1.0, -1.0, 0.5, 0.5, -0.5, 1.5], []);
var inputTokenIds = new List<int> { 0, 2, 1, 2, 4 };
var gamma = new Tensor(1, 3, [0.3,-1.7,2.1], []);
var beta = new Tensor(1, 3, [-2.2, 0.4, 1.6], []);
GradientChecker.CheckGradient(() =>
{
    return embeddingTable.EmbeddingLookup(inputTokenIds).Add(bias).GELU().LayerNorm(gamma,beta, 1e-5). MatMul(weight).Sum();
}, [embeddingTable, bias, weight,gamma,beta]);


//test tensor multiplication and backward propagation
//var tensorA = new Tensor(2, 3, new double[] { 1, 2, 3, 4, 5, 6 }, []);
//var tensorB = new Tensor(3, 2, new double[] { 7, 8, 9, 10, 11, 12}, []);

//var result = tensorA.MatMul(tensorB);
//result.Sum().Backward();

//test tensor addition and backward propagation
//var tensorA = new Tensor(1,1, new double[] { 2 }, []);
//var tensorB = new Tensor(1, 1, new double[] { 3 }, []);

//var result = tensorA.Add(tensorB);
//result.Sum().Backward();

//test tensor grad checker
//var tensorA = new Tensor(2, 3, new double[] { -1, 4, 0.7, 9, -2.1, 6 }, []);
//var tensorB = new Tensor(3, 2, new double[] { 7, 5, -3, -0.4, 6, 3.2}, []);

//GradientChecker.CheckGradient(() =>
//{
//    var tensorC = tensorA.MatMul(tensorB);
//    var tensorD = tensorC.Add(tensorC);
//    return tensorD.Sum();
//}, [tensorA, tensorB]);