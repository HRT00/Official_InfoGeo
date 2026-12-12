window.INFOGEO_DATA = {
  "paper": "https://arxiv.org/html/2605.07099v5",
  "weather": [
    {
      "id": "fog-rain",
      "label": "Fog + rain",
      "panels": {
        "satellite": "assets/fog-rain-satellite.webp",
        "drone": "assets/fog-rain-drone.webp",
        "infogeo-satellite": "assets/fog-rain-infogeo-satellite.webp",
        "infogeo-drone": "assets/fog-rain-infogeo-drone.webp",
        "baseline-satellite": "assets/fog-rain-baseline-satellite.webp",
        "baseline-drone": "assets/fog-rain-baseline-drone.webp"
      }
    },
    {
      "id": "fog-snow",
      "label": "Fog + snow",
      "panels": {
        "satellite": "assets/fog-snow-satellite.webp",
        "drone": "assets/fog-snow-drone.webp",
        "infogeo-satellite": "assets/fog-snow-infogeo-satellite.webp",
        "infogeo-drone": "assets/fog-snow-infogeo-drone.webp",
        "baseline-satellite": "assets/fog-snow-baseline-satellite.webp",
        "baseline-drone": "assets/fog-snow-baseline-drone.webp"
      }
    },
    {
      "id": "rain-snow",
      "label": "Rain + snow",
      "panels": {
        "satellite": "assets/rain-snow-satellite.webp",
        "drone": "assets/rain-snow-drone.webp",
        "infogeo-satellite": "assets/rain-snow-infogeo-satellite.webp",
        "infogeo-drone": "assets/rain-snow-infogeo-drone.webp",
        "baseline-satellite": "assets/rain-snow-baseline-satellite.webp",
        "baseline-drone": "assets/rain-snow-baseline-drone.webp"
      }
    }
  ],
  "concepts": [
    {
      "id": "campus",
      "label": "Campus buildings",
      "condition": "Fog + rain",
      "panels": {
        "satellite": "assets/concept-campus-satellite.webp",
        "satellite-pca": "assets/concept-campus-satellite-pca.webp",
        "drone": "assets/concept-campus-drone.webp",
        "drone-pca": "assets/concept-campus-drone-pca.webp",
        "affinity": "assets/concept-campus-affinity.webp",
        "weather-drone": "assets/concept-campus-weather-drone.webp",
        "weather-pca": "assets/concept-campus-weather-pca.webp",
        "weather-affinity": "assets/concept-campus-weather-affinity.webp"
      }
    },
    {
      "id": "bridge",
      "label": "River bridges",
      "condition": "Rain + snow",
      "panels": {
        "satellite": "assets/concept-bridge-satellite.webp",
        "satellite-pca": "assets/concept-bridge-satellite-pca.webp",
        "drone": "assets/concept-bridge-drone.webp",
        "drone-pca": "assets/concept-bridge-drone-pca.webp",
        "affinity": "assets/concept-bridge-affinity.webp",
        "weather-drone": "assets/concept-bridge-weather-drone.webp",
        "weather-pca": "assets/concept-bridge-weather-pca.webp",
        "weather-affinity": "assets/concept-bridge-weather-affinity.webp"
      }
    },
    {
      "id": "plaza",
      "label": "Curved plaza",
      "condition": "Fog + snow",
      "panels": {
        "satellite": "assets/concept-plaza-satellite.webp",
        "satellite-pca": "assets/concept-plaza-satellite-pca.webp",
        "drone": "assets/concept-plaza-drone.webp",
        "drone-pca": "assets/concept-plaza-drone-pca.webp",
        "affinity": "assets/concept-plaza-affinity.webp",
        "weather-drone": "assets/concept-plaza-weather-drone.webp",
        "weather-pca": "assets/concept-plaza-weather-pca.webp",
        "weather-affinity": "assets/concept-plaza-weather-affinity.webp"
      }
    }
  ],
  "retrieval": [
    {
      "altitude": 150,
      "location": 1,
      "correct": false,
      "description": "The paper attributes the recovered match at 300 m to a wider field of view and shared structural cues.",
      "panels": {
        "query": "assets/case-150-1-query.webp",
        "prediction": "assets/case-150-1-prediction.webp",
        "truth": "assets/case-150-1-truth.webp"
      }
    },
    {
      "altitude": 150,
      "location": 2,
      "correct": false,
      "description": "The wider field of view at 300 m exposes useful structures; the published top-1 prediction becomes correct.",
      "panels": {
        "query": "assets/case-150-2-query.webp",
        "prediction": "assets/case-150-2-prediction.webp",
        "truth": "assets/case-150-2-truth.webp"
      }
    },
    {
      "altitude": 150,
      "location": 3,
      "correct": false,
      "description": "This case remains unmatched at both heights. The paper discusses rooftop appearance and seasonal differences.",
      "panels": {
        "query": "assets/case-150-3-query.webp",
        "prediction": "assets/case-150-3-prediction.webp",
        "truth": "assets/case-150-3-truth.webp"
      }
    },
    {
      "altitude": 150,
      "location": 4,
      "correct": false,
      "description": "This case remains unmatched at both heights. Competing regions, including playgrounds, distract the model.",
      "panels": {
        "query": "assets/case-150-4-query.webp",
        "prediction": "assets/case-150-4-prediction.webp",
        "truth": "assets/case-150-4-truth.webp"
      }
    },
    {
      "altitude": 300,
      "location": 1,
      "correct": true,
      "description": "The paper attributes the recovered match at 300 m to a wider field of view and shared structural cues.",
      "panels": {
        "query": "assets/case-300-1-query.webp",
        "prediction": "assets/case-300-1-prediction.webp",
        "truth": "assets/case-300-1-truth.webp"
      }
    },
    {
      "altitude": 300,
      "location": 2,
      "correct": true,
      "description": "The wider field of view at 300 m exposes useful structures; the published top-1 prediction becomes correct.",
      "panels": {
        "query": "assets/case-300-2-query.webp",
        "prediction": "assets/case-300-2-prediction.webp",
        "truth": "assets/case-300-2-truth.webp"
      }
    },
    {
      "altitude": 300,
      "location": 3,
      "correct": false,
      "description": "This case remains unmatched at both heights. The paper discusses rooftop appearance and seasonal differences.",
      "panels": {
        "query": "assets/case-300-3-query.webp",
        "prediction": "assets/case-300-3-prediction.webp",
        "truth": "assets/case-300-3-truth.webp"
      }
    },
    {
      "altitude": 300,
      "location": 4,
      "correct": false,
      "description": "This case remains unmatched at both heights. Competing regions, including playgrounds, distract the model.",
      "panels": {
        "query": "assets/case-300-4-query.webp",
        "prediction": "assets/case-300-4-prediction.webp",
        "truth": "assets/case-300-4-truth.webp"
      }
    }
  ],
  "protocols": {
    "transfer": {
      "label": "Cross-dataset transfer",
      "table": "Table 1",
      "source": "https://arxiv.org/html/2605.07099v5#S4.T1",
      "domains": [
        "University-1652 → SUES-200",
        "University-1652 → DenseUAV",
        "DenseUAV → SUES-200",
        "DenseUAV → University-1652"
      ],
      "note": "Drone → Satellite. SUES-200 entries average over 150, 200, 250 and 300 m. Published table values are preserved.",
      "rows": [
        {
          "name": "MCCG",
          "values": [
            [
              70.31,
              74.58
            ],
            [
              17.54,
              13.01
            ],
            [
              80.09,
              83.18
            ],
            [
              50.52,
              55.35
            ]
          ]
        },
        {
          "name": "Sample4Geo",
          "values": [
            [
              82.03,
              85.12
            ],
            [
              33.46,
              22.28
            ],
            [
              78.94,
              81.86
            ],
            [
              37.9,
              42.54
            ]
          ]
        },
        {
          "name": "DAC",
          "values": [
            [
              87.65,
              89.8
            ],
            [
              37.81,
              26.99
            ],
            [
              86.44,
              88.7
            ],
            [
              45.41,
              50.03
            ]
          ]
        },
        {
          "name": "CAMP",
          "values": [
            [
              88.34,
              90.49
            ],
            [
              36.94,
              26.39
            ],
            [
              86.79,
              88.93
            ],
            [
              44.11,
              48.6
            ]
          ]
        },
        {
          "name": "MFRGN",
          "values": [
            [
              78.28,
              81.75
            ],
            [
              23.6,
              16.08
            ],
            [
              67.22,
              71.14
            ],
            [
              37.95,
              41.73
            ]
          ]
        },
        {
          "name": "EM-CVGL",
          "values": [
            [
              74.45,
              78.51
            ],
            [
              13.47,
              10.19
            ],
            [
              56.43,
              61.54
            ],
            [
              32.76,
              38.05
            ]
          ]
        },
        {
          "name": "CVcities",
          "values": [
            [
              90.27,
              91.77
            ],
            [
              38.87,
              28.44
            ],
            [
              89.67,
              91.34
            ],
            [
              66.08,
              70.01
            ]
          ]
        },
        {
          "name": "Game4Loc",
          "values": [
            [
              86.75,
              89.07
            ],
            [
              17.76,
              13.62
            ],
            [
              67.19,
              71.4
            ],
            [
              26.47,
              31.05
            ]
          ]
        },
        {
          "name": "MMGeo",
          "values": [
            [
              85.01,
              87.6
            ],
            [
              22.88,
              18.54
            ],
            [
              79.05,
              82.05
            ],
            [
              33.92,
              38.28
            ]
          ]
        },
        {
          "name": "InfoGeo",
          "values": [
            [
              93.38,
              94.35
            ],
            [
              39.88,
              29.13
            ],
            [
              93.42,
              94.55
            ],
            [
              68.16,
              72.15
            ]
          ]
        },
        {
          "name": "InfoGeo*",
          "values": [
            [
              95.07,
              95.85
            ],
            [
              42.3,
              31.78
            ],
            [
              93.41,
              94.52
            ],
            [
              69.37,
              73.21
            ]
          ]
        }
      ]
    },
    "university-altitude": {
      "label": "University-1652 → SUES: altitude",
      "table": "Table 9",
      "source": "https://arxiv.org/html/2605.07099v5#A3.T9",
      "domains": [
        "150 m",
        "200 m",
        "250 m",
        "300 m"
      ],
      "note": "Train on University-1652; evaluate SUES-200 at each flight altitude. Drone → Satellite.",
      "rows": [
        {
          "name": "MCCG",
          "values": [
            [
              57.62,
              62.8
            ],
            [
              66.83,
              71.6
            ],
            [
              74.25,
              78.35
            ],
            [
              82.55,
              85.57
            ]
          ]
        },
        {
          "name": "Sample4Geo",
          "values": [
            [
              70.05,
              74.93
            ],
            [
              80.68,
              83.9
            ],
            [
              87.35,
              89.72
            ],
            [
              90.03,
              91.91
            ]
          ]
        },
        {
          "name": "DAC",
          "values": [
            [
              76.65,
              80.56
            ],
            [
              86.45,
              89.0
            ],
            [
              92.95,
              94.18
            ],
            [
              94.53,
              95.45
            ]
          ]
        },
        {
          "name": "CAMP",
          "values": [
            [
              78.9,
              82.38
            ],
            [
              86.83,
              89.28
            ],
            [
              91.95,
              93.63
            ],
            [
              95.68,
              96.65
            ]
          ]
        },
        {
          "name": "MFRGN",
          "values": [
            [
              65.9,
              70.93
            ],
            [
              74.28,
              78.38
            ],
            [
              85.05,
              87.61
            ],
            [
              87.88,
              90.06
            ]
          ]
        },
        {
          "name": "EM-CVGL",
          "values": [
            [
              60.03,
              65.69
            ],
            [
              71.5,
              76.17
            ],
            [
              80.35,
              83.85
            ],
            [
              85.93,
              88.34
            ]
          ]
        },
        {
          "name": "Game4Loc",
          "values": [
            [
              79.03,
              82.5
            ],
            [
              86.03,
              88.37
            ],
            [
              90.25,
              92.08
            ],
            [
              91.7,
              93.32
            ]
          ]
        },
        {
          "name": "MMGeo",
          "values": [
            [
              73.08,
              77.45
            ],
            [
              82.73,
              85.92
            ],
            [
              90.33,
              92.03
            ],
            [
              93.9,
              95.01
            ]
          ]
        },
        {
          "name": "CVcities",
          "values": [
            [
              82.73,
              85.6
            ],
            [
              90.08,
              91.63
            ],
            [
              94.35,
              95.12
            ],
            [
              93.9,
              94.74
            ]
          ]
        },
        {
          "name": "InfoGeo",
          "values": [
            [
              90.87,
              92.53
            ],
            [
              94.2,
              95.12
            ],
            [
              96.08,
              96.3
            ],
            [
              96.31,
              96.75
            ]
          ]
        },
        {
          "name": "InfoGeo*",
          "values": [
            [
              91.8,
              93.18
            ],
            [
              95.4,
              96.15
            ],
            [
              96.58,
              97.08
            ],
            [
              96.48,
              97.0
            ]
          ]
        }
      ]
    },
    "dense-altitude": {
      "label": "DenseUAV → SUES: altitude",
      "table": "Table 10",
      "source": "https://arxiv.org/html/2605.07099v5#A3.T10",
      "domains": [
        "150 m",
        "200 m",
        "250 m",
        "300 m"
      ],
      "note": "Train on DenseUAV; evaluate SUES-200 at each flight altitude. Drone → Satellite.",
      "rows": [
        {
          "name": "MCCG",
          "values": [
            [
              64.72,
              69.64
            ],
            [
              78.95,
              82.27
            ],
            [
              87.38,
              89.54
            ],
            [
              89.3,
              91.27
            ]
          ]
        },
        {
          "name": "Sample4Geo",
          "values": [
            [
              67.0,
              71.54
            ],
            [
              84.18,
              86.62
            ],
            [
              84.93,
              87.41
            ],
            [
              79.65,
              81.86
            ]
          ]
        },
        {
          "name": "DAC",
          "values": [
            [
              82.43,
              85.19
            ],
            [
              87.23,
              89.35
            ],
            [
              89.7,
              91.52
            ],
            [
              86.38,
              88.72
            ]
          ]
        },
        {
          "name": "CAMP",
          "values": [
            [
              72.3,
              76.12
            ],
            [
              89.63,
              91.59
            ],
            [
              90.53,
              92.35
            ],
            [
              94.68,
              95.66
            ]
          ]
        },
        {
          "name": "MFRGN",
          "values": [
            [
              61.5,
              66.09
            ],
            [
              62.3,
              66.97
            ],
            [
              72.33,
              75.58
            ],
            [
              72.73,
              75.9
            ]
          ]
        },
        {
          "name": "EM-CVGL",
          "values": [
            [
              40.45,
              46.23
            ],
            [
              51.78,
              57.44
            ],
            [
              62.67,
              67.64
            ],
            [
              70.82,
              74.83
            ]
          ]
        },
        {
          "name": "Game4Loc",
          "values": [
            [
              53.2,
              58.94
            ],
            [
              66.53,
              70.85
            ],
            [
              73.85,
              77.25
            ],
            [
              75.18,
              78.55
            ]
          ]
        },
        {
          "name": "MMGeo",
          "values": [
            [
              76.15,
              79.48
            ],
            [
              77.03,
              80.23
            ],
            [
              80.02,
              82.9
            ],
            [
              82.98,
              85.59
            ]
          ]
        },
        {
          "name": "CVcities",
          "values": [
            [
              80.2,
              83.24
            ],
            [
              89.73,
              91.54
            ],
            [
              93.83,
              94.87
            ],
            [
              94.9,
              95.65
            ]
          ]
        },
        {
          "name": "InfoGeo",
          "values": [
            [
              88.18,
              90.33
            ],
            [
              93.1,
              94.21
            ],
            [
              96.0,
              96.6
            ],
            [
              96.25,
              96.7
            ]
          ]
        },
        {
          "name": "InfoGeo*",
          "values": [
            [
              88.7,
              90.73
            ],
            [
              93.2,
              94.33
            ],
            [
              95.55,
              96.23
            ],
            [
              96.18,
              96.77
            ]
          ]
        }
      ]
    },
    "weather": {
      "label": "Adverse weather",
      "table": "Table 3",
      "source": "https://arxiv.org/html/2605.07099v5#S5.T3",
      "domains": [
        "Fog + rain",
        "Rain + snow",
        "Fog + snow"
      ],
      "note": "University-1652 → SUES-200 under adverse weather, averaged across four altitudes. See Table 11 for altitude details.",
      "rows": [
        {
          "name": "Sample4Geo",
          "values": [
            [
              37.39,
              44.13
            ],
            [
              45.8,
              51.58
            ],
            [
              26.68,
              33.05
            ]
          ]
        },
        {
          "name": "DAC",
          "values": [
            [
              73.23,
              76.72
            ],
            [
              68.97,
              73.07
            ],
            [
              45.02,
              50.57
            ]
          ]
        },
        {
          "name": "CVcities",
          "values": [
            [
              75.11,
              79.06
            ],
            [
              85.23,
              87.79
            ],
            [
              72.33,
              76.51
            ]
          ]
        },
        {
          "name": "InfoGeo",
          "values": [
            [
              81.55,
              84.66
            ],
            [
              90.3,
              91.92
            ],
            [
              76.81,
              81.25
            ]
          ]
        },
        {
          "name": "InfoGeo*",
          "values": [
            [
              82.8,
              85.49
            ],
            [
              92.29,
              93.56
            ],
            [
              79.95,
              82.95
            ]
          ]
        }
      ]
    }
  },
  "logs": [
    {
      "label": "DenseUAV",
      "metrics": [
        89.85,
        97.475,
        98.875,
        91.6127
      ],
      "source": "https://github.com/HRT00/Official_InfoGeo/blob/main/results/dense_to_sues150/eval.log",
      "sha256": "12ed0157770363bff188684e8d0df59b33f003b3a9c41247b3fabc41e262a8bf"
    },
    {
      "label": "University-1652",
      "metrics": [
        92.725,
        97.95,
        99.175,
        93.9302
      ],
      "source": "https://github.com/HRT00/Official_InfoGeo/blob/main/results/university_to_sues150/eval.log",
      "sha256": "90363b45fa5d65cb4523f5896161009e7e7c3974c3a447463f519dfd5bf5aae7"
    }
  ]
};
