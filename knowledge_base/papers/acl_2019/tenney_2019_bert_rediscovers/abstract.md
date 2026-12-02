# BERT Rediscovers the Classical NLP Pipeline

This paper uses edge probing to show that BERT's internal representations learn linguistic structures in a specific layer order: early layers encode part-of-speech, middle layers syntactic structure, and late layers semantic role and coreference. The paper introduces 'scalar mixing' probing that learns weights per layer, revealing which layers are most informative for each linguistic task. This provides a roadmap for which layers to probe for different types of information.
