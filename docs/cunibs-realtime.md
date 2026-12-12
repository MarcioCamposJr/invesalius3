# Campo elétrico com cuNIBS

Instale o cuNIBS em um ambiente Python separado do InVesalius. Use o extra CUDA
compatível com a GPU. Por exemplo:

```powershell
python -m pip install "cunibs[cu13]==0.6.0"
```

1. Abra a ressonância usada para obter a malha do SimNIBS.
2. Entre no modo de neuronavegação e configure uma bobina.
3. Em **Imports Section → E-Field → Start cuNIBS**, selecione o executável Python
   do ambiente cuNIBS e a malha da cabeça (`.msh` ou `.h5`). Informe o nome do
   modelo da bobina no cuNIBS, dI/dt em A/s e o limite da escala em V/m.
4. Inicie a navegação. O mapa mostra a magnitude `|E|` na superfície de substância
   cinzenta (tag 1002). A primeira atualização inclui a inicialização do solver.
5. Use **Stop cuNIBS** no painel para encerrar o cálculo.

## Testar com o rastreador de depuração

Em **Navigation Section**, selecione **Debug tracker device (approach)** e faça
o registro de depuração com uma bobina. Defina um alvo de bobina acima do
escalpo, com a orientação do modelo escolhido. Ative **Start cuNIBS** no painel
**E-Field** e inicie a navegação. O mapa começa a aparecer quando o rastreador
virtual publica uma pose em que a bobina fica fora do escalpo.

A opção `--debug-efield` pertence ao fluxo legado que importa valores de um CSV.
Para este teste, o modo de depuração é o do rastreador.