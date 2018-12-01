3.a
```python 
#Create a query that returns the name of the most popular item in every state and the state.*
WITH 
	m
AS (
	SELECT
		c.state,
		t.product_id,
		t.customer_id,
		c.customer_id,
		count(*) ct
	FROM
		customers c
	JOIN 
		transactions t
	ON 
		t.customer_id = c.customer_id
	GROUP BY
		c.state, t.product_id
	ORDER BY ct DESC, c.state, t.product_id
)

SELECT one.product_id, p.product_id, p.product_name, one.state
FROM products p
INNER JOIN
(SELECT m.product_id, MAX(m.ct) as mx, m.state
	FROM m
	GROUP BY m.state) one
ON 
	one.product_id = p.product_id
ORDER BY one.state

/*
"8"	"8"	" E. Vixen"	"AK"
"19"	"19"	" Earbang"	"AL"
"11"	"11"	" Captain Bamboo"	"AR"
"5"	"5"	" Airplex"	"DC"
"4"	"4"	" DyeNamo"	"IA"
"9"	"9"	" Affluex"	"ID"
"1"	"1"	" Ear Blind"	"IN"
"21"	"21"	" Earthmark"	"LA"
"39"	"39"	" Dyenamic"	"MD"
"9"	"9"	" Affluex"	"MN"
"49"	"49"	" DyoRama"	"MO"
"27"	"27"	" Eargo"	"NC"
"45"	"45"	" Capri-corndog"	"OR"
"14"	"14"	"Aesthetic Bug Gloss"	"SC"
"8"	"8"	" E. Vixen"	"SD"
"40"	"40"	" Captain Fennel"	"TN"
"15"	"15"	" Air Bingo"	"TX"
"46"	"46"	" Candy Palanquin"	"VT"
"6"	"6"	" Captain Fennel"	"WA"
"5"	"5"	" Airplex"	"WV"
*/
```

3.b
```python

SELECT
	c.state,
	c.name,
	t.customer_id,
	c.customer_id,
	sum(t.transact_amt) s
FROM
	customers c
JOIN 
	transactions t
ON 
	t.customer_id = c.customer_id
GROUP BY c.name
ORDER BY s DESC 
LIMIT 5

/*
"SD"	"Oran Sawayn"	"5"	"5"	"33773.66"
"MD"	"Nayeli Johnston"	"20"	"20"	"33130.55"
"IN"	"Prof. Carmelo Hodkiewicz"	"22"	"22"	"30644.56"
"WA"	"Ransom Greenholt"	"17"	"17"	"29936.68"
"AK"	"Julian Jacobi"	"26"	"26"	"29211.52"
*/
```
3.c
```python
SELECT
		c.email,
		count(t.product_id) c,
		t.product_id,
		t.customer_id,
		c.customer_id,
		t.transact_at
FROM
	customers c
JOIN 
	transactions t
ON 
	t.customer_id = c.customer_id
WHERE 
	(c.email LIKE '%@gmail.com%' ) AND (t.transact_at >= date('now','-30 day')) #or '2018-03-18' for the most recent
GROUP BY
	t.product_id
ORDER BY c DESC

/*
0 rows
*/
```