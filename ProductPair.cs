using Microsoft.ML.Data;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace MyHandMLApp;
public class ProductPair
{
    [LoadColumn(0)]
    public float ProductId { get; set; }

    [LoadColumn(1)]
    public float CoPurchasedProductId { get; set; }

    [LoadColumn(2)]
    public string Category { get; set; }

    [LoadColumn(3)]
    public string Brand { get; set; }

    [LoadColumn(4)]
    public float Price { get; set; }

    [LoadColumn(5)]
    public bool Label { get; set; }
}

