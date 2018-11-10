This capstone project proposal uses this data base: https://www.kaggle.com/aparnashastry/building-permit-applications-data which is a database of SF city permits between 2013 and the first two months of 2018.

# What is the problem you are attempting to solve?
I want to use this database to predict trends in neighborhood development.

# How is your solution valuable?
Understanding trends will allow both the city of SF to understand how its city is changing, and developers/investors to understand what areas are "hot" and to see if there might be any areas that are ready for development in the near future.

# What is your data source and how will you access it?
The database is available on kaggle.  https://www.kaggle.com/aparnashastry/building-permit-applications-data which is a database of SF city permits between 2013 and the first two months of 2018.

# What techniques from the course do you anticipate using?
Time series analysis.  From material online it appears that using XGboost might also work.  I would also do some GPS mapping, to get the feel for the geographical distribution of the permits.

# What do you anticipate to be the biggest challenge you’ll face?
The database is missing a great deal of information.  So most of the columns will not be useful.  Even still, the basic information is mostly filled out (when permits were initiated and what locations those permits belong to). 

The biggest challenges I anticipate is the lack of time data.  I only have 4 complete years to work with, this may not provide enough of a trend.  Ideally, I would like data from 2008, so that I can see this epoch of development starting with the bailout which reset the industry. 