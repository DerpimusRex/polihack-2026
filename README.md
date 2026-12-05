# PetCopilot Telemetry

Dashboard offline, în browser, pentru telemetria bicicletei și rapoarte zilnice locale.

## Pages

- `index.html` afișează în timp real aderența, suprafața, temperatura, umiditatea, datele IMU și alertele.
- `raport-zilnic.html` înregistrează rapoarte zilnice în browser, cu acord explicit și profiluri locale separate. Include export JSON și ștergerea profilurilor sau rapoartelor.

## Run

Deschide `index.html` sau `raport-zilnic.html` în Microsoft Edge ori Google Chrome. Conectează ESP32 cu un cablu USB pentru date, apasă **Connect ESP32 (USB)** și selectează portul serial al plăcii. Conexiunea serială folosește 115200 baud. Pentru rapoarte zilnice, deschide pagina raportului, selectează un profil și activează colectarea locală înainte de conectare.

Firmware-ul trebuie să trimită câte un obiect JSON terminat cu newline pentru fiecare pachet de telemetrie, de exemplu:

```json
{"mu":0.72,"surface":"GRAVEL","temp":8.4,"hum":82,"roll":14.2,"gyro":22.5,"vib":0.31,"speed":18.6,"gpsValid":true,"impact":0,"impactG":1.1,"alert":0,"ms":8}
```

## Data and limitations

- Rapoartele zilnice sunt păstrate în stocarea locală a browserului; nu sunt trimise la un server.
- Colectarea are loc doar cât timp pagina raportului este deschisă, colectarea locală este activată și se primesc date de la ESP32.
- Raportul sumarizează momentan aderența, viteza GPS validă, alertele și impacturile posibile. Un impact posibil nu confirmă un accident și nu se calculează un scor pentru reduceri.
- Înregistrarea pe microSD și descărcarea ulterioară de pe ESP32 nu sunt încă implementate în acest site.
