def discounted_returns(rewards , gamma = 0.99):
	returns = []
	G =0
	for r in reversed(rewards):
		G = G*gamma + r
		returns.append(G)
	returns.reverse()
	return returns

print(discounted_returns([1,1,1]))
