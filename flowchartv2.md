# Flowchart for decision making on mitigations and risk for AI models trained in sensitive data
 This is designed as a flowchart but *should* map onto the information needed for extending the statbarn taxomony

```mermaid
---
config:
  theme: 'base'
  themeVariables:
    fontSize: 28px



---


flowchart LR

classDef invisible fill:none,stroke:0px,stroke-width:0px,width:0px,height:0px ;
classDef riskStyle fill:lightpink ;
classDef mitigationStyle fill:lightgreen ;
    
classDef constant fill:lightblue,shape:stadium ;
classDef sometext shape:text ;
classDef roundedorange fill:orange, shape:rounded;
classDef roundedred fill:red,shape: rounded;

subgraph MitigationByModelAccessControls["`**MitigationByModelAccessControls**`"]
    ModelQueryServer[Deployment on secure server with restricted access ]   
    ModelQueryServer-->|hasParameter| whitelist[list of permitted IPaddresses]:::constant       
    ModelQueryServer-->|hasParameter| throttling[controls on volume of queries]:::constant
    ModelQueryServer-->|mitigatesRisks| mitigatesMAC[Extraction
        Attribute Inference 
        Membership Inference ]
   style mitigatesMAC fill:pink
end
style MitigationByModelAccessControls fill:lightgreen

subgraph MitigationByStandardSDC["`**MitigationByStandardSDC**`"]
   StandardSDC[Application of standard SDC proceedures]
   StandardSDC -->|hasParameter| minthresh["Minimum Group Size"]:::constant
   StandardSDC -->|hasParameter| mindof["Minimum Degrees of Freedom"]:::constant
   StandardSDC -->|hasParameter| nozeros["Zeros indicate class disclosure"]:::constant
   AccComment1@{ shape: text, label: "unlikely to be disclosive
   except small groups in confusion matrix" } --> StandardSDC
end
style MitigationByStandardSDC fill:lightgreen



%% Here's the main block
EgressType{Type of egress?} 
EgressType -->|trained model| Destination{Destination of egress}
EgressType -->|performance metrics| MitigationByStandardSDC

%% Destination of egress
Destination -->|Servers with access controls| MitigationByModelAccessControls
Destination ---->|Outside World| OUTSIDEWORLD[GO TO FIG2]
style OUTSIDEWORLD fill:yellow

```

# Flowchart for trained model being released to outside world- safety case based on low impact of data leakge from model

```mermaid
---
config:
  theme: 'base'
  themeVariables:
    fontSize: 28px



---


flowchart LR

classDef invisible fill:none,stroke:0px,stroke-width:0px,width:0px,height:0px ;
classDef riskStyle fill:lightpink ;
classDef mitigationStyle fill:lightgreen ;
    
classDef constant fill:lightblue,shape:stadium ;
classDef sometext shape:text ;
classDef roundedorange fill:orange, shape:rounded;
classDef roundedred fill:red,shape: rounded;



subgraph MitigationByKAnonymity["`**MitigationByKAnonymity**`"]
    direction LR
    KAnon[preprocessing renders data k-anonymous]
    KAnon -->|hasParameter| K[K]:::constant
    KAnon-->|mitigatesRisks| mitigatesK[Extraction
        Attribute Inference 
        Membership Inference ]
    style mitigatesK fill:pink

    Kcomment@{ shape: text, label: "equivalent to MinThreshold for cell counts." } -.- K
end
style MitigationByKAnonymity fill:lightgreen

subgraph MitigationByPIIRemoval["`**MitigationByPIIREmoval**`"]
    direction LR
    Pseudonymised[All PII removed from training data]
    Pseudonymised -->|hasProcess|datasetspecific[data set specific]
    Pseudonymised-->|mitigatesRisks| mitigatesPII[Extraction
        Attribute Inference 
        Membership Inference ]
    style mitigatesPII fill:pink
end
style MitigationByPIIRemoval fill:lightgreen


subgraph MitigationByDPEmbedding["`**MitigationByDPEmbedding**`"]
     direction LR
   DPE["`Data is transformed **prior to modelling** using Differentially Private method`"]
    DPE -->|hasParameter|epsilonDPE([epsilon:strength of guarantee]):::constant
    DPE-->|mitigatesRisks| mitigatesDPE[Extraction
        Attribute Inference 
        Membership Inference ]
   style mitigatesDPE fill:pink

    epsiloncomment@{ shape: text, label: "Non-trivial to configure protect against class disclosure" } -.-epsilonDPE
end
style MitigationByDPEmbedding fill:lightgreen







%% Here's the main block
OUTSIDEWORLD[Trained Model being released to outside world] -->ImpactBasedMitigation{Is the Safety Case based on low likelihood or low impact?}
ImpactBasedMitigation -->|Low Impact| NoDups{Is there only one record per individual?}
NoDups --> Yes:::invisible
Yes -->|hasSourceOfEvidence| MitigationByDPEmbedding
Yes -->|hasSourceOfEvidence| MitigationByKAnonymity
Yes -->|hasSourceOfEvidence| MitigationByPIIRemoval
NoDups --> No:::invisible
No -->|hasSourceOfEvidence| MitigationByPIIRemoval

%%personal data going to the real world
ImpactBasedMitigation ------>|Low Likelihood| SENSITIVEOUTSIDE[GO TO Fig 3]
style SENSITIVEOUTSIDE fill:yellow

```

# Flowchart for model egress decisions: sensitive data used to train model being released to outside world
```mermaid
---
config:
  theme: 'base'
  themeVariables:
    fontSize: 28px
---


flowchart LR

classDef invisible fill:none,stroke:0px,stroke-width:0px,width:0px,height:0px ;
classDef riskStyle fill:lightpink ;
classDef mitigationStyle fill:lightgreen ;
    
classDef constant fill:lightblue,shape:stadium ;
classDef sometext shape:text ;
classDef roundedorange fill:orange, shape:stadium;
classDef roundedred fill:red,shape: stadium;


subgraph RiskOfMIAAIA["`Additional Risks`"]
direction LR
   Secondary["` Membership Inference attacks<br> Attribute Inference Attacks`"]
   Secondary-->|hasLikelihood| expensive["Expensive to measure accurately" ]
   Secondary -->|hasEstimatedLikelihood| noconsensus["noconsensus"]
    Secondary -->|hasMitigation| noconsensus

   style noconsensus shape:circle, fill:pink 
    secondarycomment@{ shape: text, label: "Highly active research field, no meaningful consensus on cost-efficient measurement or defence" } -.-noconsensus
   Secondary2["`Models can be repurposed - violating consent`"] -->|hasLikelihood| high["High"]:::constant
end

style RiskOfMIAAIA fill:lightpink

subgraph RiskOfExtraction["`**RiskOfExtraction**`"]
  Extraction(Prompts can trigger regurgitation)
  Extraction --> |hasLikelihood| unquantifiable["difficult to reliably quantify"]
  style unquantifiable shape:circle, fill:pink   
  %%Extraction --> |hasMitigation| Pseudonymised
  %%Extraction --> |hasMitigation| ModelQueryServer[Model Access Controls]  
  extractcomment@{ shape: text, label: "Highly active research field, no meaningful consensus on defence" } -.-unquantifiable
end
style RiskOfExtraction fill:lightpink

subgraph RiskOfExplicitlyStoredData["`**RiskOfExplicitlyStoredData**`"]
    ExplicitlyStoredData(Model explicitly stores data that can be accessed) 
    ExplicitlyStoredData -->|hasLikelihood| certain["100%"]:::constant
    style certain shape:circle, fill:#f11 
    %%ExplicitlyStoredData -->|hasMitigation| KAnon
    %%ExplicitlyStoredData -->|hasMitigation| DPE
    %%ExplicitlyStoredData -->|hasMitigation| Pseudonymised
end
style RiskOfExplicitlyStoredData fill:lightpink


%% Here's the main block
SENSITIVE[Trained model with high impact of leakage] --> Type{Basis of prediction}

%% instance based - no
Type -->|Comparison to stored data| CatA(["`**CategoryA:** <br>Instance-based models<br> e.g. Support Vector Machines`"]):::roundedred

CatA -->|hasRisk| RiskOfExplicitlyStoredData
certain -->Refuse["`**Refuse** <br> no prospect of change`"]
style Refuse shape:stadium, fill:red

%% Gen AI - No
Type -->|SequenceBased| CatB(["`**Category B**  e.g. Generative AI`"]):::roundedred 
CatB---|hasRisk| RiskOfExtraction 
CatB---|hasRisk| RiskOfMIAAIA
RiskOfExtraction-->RefuseAtPresent["`**Refuse At Present** <br>Active research area`"]
RiskOfMIAAIA -->RefuseAtPresent
style RefuseAtPresent shape:stadium, fill:red

%% Cat C Maybe 
Type ---> |Independent per record| CatC(["`**Category C:** Independent predictions for each input`"]):::roundedorange
CatC ---> GOTO4["Goto figure 4"]
style GOTO4 fill:yellow

```

# Flowchart: 'Category C' models trained on sensistive data being released to outside world
```mermaid
---
config:
  theme: 'base'
  themeVariables:
    fontSize: 28px
---


flowchart LR

classDef invisible fill:none,stroke:0px,stroke-width:0px,width:0px,height:0px ;
classDef riskStyle fill:lightpink ;
classDef mitigationStyle fill:lightgreen ;
    
classDef constant fill:lightblue,shape:stadium ;
classDef sometext shape:text ;
classDef roundedorange fill:orange, shape:stadium;
classDef roundedred fill:red,shape: stadium;





subgraph MitigationByDPOptimiser["`**MitigationByDPOptimiser**`"]
    direction LR
    DPO[optimiser is Differentially Private]
    DPO -->|hasParameter|epsilonO[epsilon:strength of guarantee]:::constant
    DPO -->|hasRestriction| duplicatesDPO[Invalid if individuals may have duplicate records]
    style duplicatesDPO fill:lightblue
    epsiloncommentO@{ shape: text, label: "Non-trivial to configure to protect against class disclosure" } -.-epsilonO
end
style MitigationByDPOptimiser fill:lightgreen

subgraph MitigationByAttackInvulnerability["`**MitigationByAttackInvulnerability**`"]
    direction LR
    Invulnerability[Attack predictions no better than random guessing ]   
    Invulnerability-->|hasParameter| alpha[threshold for probability result occurs by chance]:::constant
end
style MitigationByAttackInvulnerability fill:lightgreen





subgraph RiskofMembershipInference["`**RiskofMembershipInference**`"]
    MembershipInference(Behaviour of model for a record supports inference it  was part of the training set)
    MembershipInference -->|hasLikelihood| estimated["`**estimated** by attacks`"]
      style estimated shape:circle, fill:yellow   

    %%MembershipInference --> |hasMitigation|KAnon
    %%MembershipInference -->|hasMitigation| Pseudonymised
    MembershipInference ---->|hasMitigation| DPO
    MembershipInference ---->|hasMitigation| Invulnerability
end
style RiskofMembershipInference fill:lightpink

subgraph RiskOfAttributeInference["`**RiskOfAttributeInference**`"]
    AttributeInference(Behaviour of model for different completions of a partial record supports inference of missing values)
    AttributeInference -->|hasLikelihood| estimated2["`**estimated** by attacks`"]
      style estimated2 shape:circle, fill:yellow   

    %%AttributeInference --> |hasMitigation|KAnon
    %%AttributeInference -->|hasMitigation| Pseudonymised
    AttributeInference ---->|hasMitigation| DPO
    AttributeInference ---->|hasMitigation| Invulnerability

end
style RiskOfAttributeInference fill:lightpink

subgraph RiskOfSmallGroups["`**RiskOfSmallGroups**`"]
direction LR
  SmallGroups(Model partitions data so that it effectivly reports on small groups of records)
  SmallGroups -->|HasLikelihood| calculatedSG["`**calculated** by attack`"]
end
style RiskOfSmallGroups fill:lightpink

subgraph RiskOfClassDisclosure["`**RiskOfClassDisclosure**`"]
direction LR
  ClassDisclosure(Model reports some values do not occur - classification -- or upper/lower bounded or some small groups of records --regression f)
  ClassDisclosure -->|HasLikelihood| calculatedCD["`**calculated** by attack`"]
end
style RiskOfClassDisclosure fill:lightpink


subgraph RiskOfFullySpecifiedModel["`**RiskOfFullySpecifiedModel**`"]
  direction LR
  FullySpecified[Low Residual Degrees of Freedom means model is effectively a lookup table]
    FullySpecified -->|HasLikelihood| calculatedFS["`**Calculated** by attack`"]
          style calculatedFS shape:circle, fill:lightgreen   
    FScomment@{ shape: text, label: "Standard SDC process to measure DoF" } -.- calculatedFS
end
style RiskOfFullySpecifiedModel fill:lightpink

%% Here's the main block
CatC(["`**Category C:** Independent predictions for each input`"]):::roundedorange
CatC ----->LabelType{Type of prediction}
LabelType -->|semi-structured|Segmentation([C3: Segmentation, Regions of Interest]):::roundedorange
Segmentation -->|hasRisk| MembershipInference

LabelType -->|labels from unordered set|Classification([C2: Classification Models]):::roundedorange

LabelType -->|labels from ordered set|Regression([C1: Regression Models]):::roundedorange


Classification -->Common[Supervised Learner]:::roundedorange
Regression -->|Nature of Variables|SpecialReg{All independent variables are continuous, cannot build piecewise models}
SpecialReg  -->|No| Common
SpecialReg -->|Yes| RiskOfFullySpecifiedModel

Common -->|hasRisk|RiskofMembershipInference
Common -->|hasRisk| RiskOfAttributeInference
Common -->|hasRisk| RiskOfSmallGroups
Common -->|hasRisk| RiskOfClassDisclosure
Common -->|hasRisk| RiskOfFullySpecifiedModel

```



## Takeaway points:
- For clarity, a lot of links between risks and mitigation are missed (see pink boxes within some green boxes)

1. Safety Case based on _Release to model access server_
  -  subsumes a set of questions about who is responsible for ongoing performance monitoring and recall,
  - safety case is essentially that cyber-security controls mean that privacy attacks cannot be mounted

2. Safety Case based on _Risks Having Low impact_
 - essentially argument is that  preprocessing transforms records so they would be ok to release 
 - there are various conditions on the validity of potential sets of evidence that could be collected

3. It is to distinguish between identity level and record level risks, forexample:
  - a person has multiple records for different hospital visits
  - the PII may be an artefact within a record (phrase within text, unique tattoo, or  set of pins in rebuilt leg ...)


4. Instance based models are only ok if you make the 'low impact' case
  - **This guidance wil not change in the foreseeable future**

5. Generative AI poses a lot of risks which make it hard to make a safety case for release beyond the TREs control
   - foundation models,  or ones with e.g. LoRA adapters for fine-tuning, can be repurposed which might:
      - expose the data
      - break the basis of consent / project approval -- **and the ICO guidelines**. 
   - Typically too expensive to train muiltiple reference models for risk assessment 
      - so strongest attacks cannot be run
      - there is no consensus on defences, or best ways to estimate risk likelihood
   - There is [precedence from the US NIH](https://grants.nih.gov/grants/guide/notice-files/NOT-OD-25-081.html) the Generative AI models trained on human genomic data should not be released
   - **This guidance here may change in the  future**


5. Differential Privacy is not a 'catch-all' solution
  - work needed on how to explain to public
  - how to identify when it is appropriate
