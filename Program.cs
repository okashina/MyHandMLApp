using Microsoft.ML;
using Microsoft.ML.Trainers.FastTree;
using MyHandMLApp;

var mlContext = new MLContext();

var data = mlContext.Data.LoadFromTextFile<ProductPair>(
    path: "copurchase.csv",
    hasHeader: true,
    separatorChar: ',');

var dataProcessPipeline = mlContext.Transforms.Categorical.OneHotEncoding("CategoryEncoded", "Category")
    .Append(mlContext.Transforms.Categorical.OneHotEncoding("BrandEncoded", "Brand"))
    .Append(mlContext.Transforms.Concatenate("Features",
        "ProductId", "CoPurchasedProductId", "CategoryEncoded", "BrandEncoded", "Price"));

var trainer = mlContext.BinaryClassification.Trainers.FastTree(labelColumnName: "Label", featureColumnName: "Features");

var trainerOptions = new FastTreeBinaryTrainer.Options
{
    LabelColumnName = "Label",
    FeatureColumnName = "Features",
    NumberOfLeaves = 50,              // More leaves = more model complexity
    NumberOfTrees = 200,              // More trees = longer training
    MinimumExampleCountPerLeaf = 10,  // Fewer = finer splits (may overfit if too low)
    LearningRate = 0.2                // Lower = slower, more accurate learning
};

var trainingPipeline = dataProcessPipeline
    .Append(mlContext.BinaryClassification.Trainers.FastTree(trainerOptions));


//var trainingPipeline = dataProcessPipeline.Append(trainer);

var trainedModel = trainingPipeline.Fit(data);

var predictor = mlContext.Model.CreatePredictionEngine<ProductPair, ProductPrediction>(trainedModel);

var split = mlContext.Data.TrainTestSplit(data, testFraction: 0.2);
var model = trainingPipeline.Fit(split.TrainSet);

var predictions = model.Transform(split.TestSet);
var metrics = mlContext.BinaryClassification.Evaluate(predictions, "Label");

Console.WriteLine($"Accuracy: {metrics.Accuracy:F2}");
Console.WriteLine($"AUC: {metrics.AreaUnderRocCurve:F2}");
Console.WriteLine($"F1 Score: {metrics.F1Score:F2}");


var sample = new ProductPair
{
    ProductId = 101,
    CoPurchasedProductId = 104,
    Category = "Electronics",
    Brand = "Sony",
    Price = 199.99f
};

var prediction = predictor.Predict(sample);

Console.WriteLine($"Predicted: {prediction.PredictedLabel}, Score: {prediction.Score}, Probability: {prediction.Probability}");

mlContext.Model.Save(trainedModel, data.Schema, "product_recommender_model.zip");


