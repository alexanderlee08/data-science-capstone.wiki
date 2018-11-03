This capstone is centered around discovering and predicting trends of San Francisco city building permit issuance. 
 The data for this comes from https://www.kaggle.com/aparnashastry/building-permit-applications-data.

The issuance and completion of building permits allows cities, developers, realtors and residents to understand how a city is changing.  Real estate and real estate development remains one of, if not the most asset intensive industry humans engage in, at least terms of GDP.  The top wealthiest individuals do so because of land and property.  Property increases or decreases in value due to the neighborhood and the residents and users of buildings.

There are plenty of direct metrics for determining property value.  Among them are demographics of the residents (including traffic flow, age and income level, density) as well as numbers associated with the property itself, such as the price of transactions and the amount of rent.  An under explored indirect metric would be the issuance of building permits. 

Building permits can be used to predict future trends for value of property and use.  Building permits can show which areas are being heavily improved, which can predict increases (or decreases) in rent, transaction and shifts in population and use.  From the municipal level, building permits can tell us how residents respond to changes in the economy, city policy and desired lifestyles.

It is beyond the scope of this capstone to examine too deeply into building permits due to the amount of incomplete information in this dataset.  As a result, we will be looking primarily into the number of permits issued and the number of permits completed.

Due to the type of data involved, we will use some minimal geographical data to help segregate the permits.  For the rest of the analysis we will do a time series analysis and see if there isn't any trends that can tell us what is happening the city of San Francisco.

# Data Engineering

A quick examination of this data revel